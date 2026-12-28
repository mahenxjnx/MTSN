import requests
from bs4 import BeautifulSoup
import json
import os
import time
import re

from datetime import datetime
from urllib.parse import urljoin, urlparse

# --------------------------------
# 1. PROJECT PATH
# --------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "website"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------
# 2. WEBSITE HEADERS
# --------------------------------

HEADERS = {
    "User-Agent": "Mozilla/5.0 MothersonIQResearchBot/1.0"
}

# --------------------------------
# 3. EXTRACT WEBSITE INFORMATION
# --------------------------------

def collect_website_data(url):

    try:

        print("\nCollecting:", url)

        response = requests.get(
            url,
            headers=HEADERS,
            timeout=20
        )

        response.raise_for_status()

        # Check whether response is HTML
        content_type = response.headers.get(
            "Content-Type", ""
        )

        if "text/html" not in content_type.lower():
            print("Not an HTML webpage. Skipping.")
            return None

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        # Remove unnecessary elements
        for element in soup([
            "script",
            "style",
            "noscript",
            "svg",
            "footer",
            "nav"
        ]):
            element.decompose()

        # Extract page title
        title = (
            soup.title.get_text(strip=True)
            if soup.title else "No Title"
        )

        # Extract headings
        headings = []

        for heading in soup.find_all(
            ["h1", "h2", "h3"]
        ):
            headings.append(
                heading.get_text(" ", strip=True)
            )

        # Extract paragraphs
        paragraphs = []

        for paragraph in soup.find_all("p"):

            text = paragraph.get_text(
                " ",
                strip=True
            )

            if text:
                paragraphs.append(text)

        # Extract complete visible page text
        content = soup.get_text(
            separator=" ",
            strip=True
        )

        # Photos that have a description (skips logos and icons)
        images = []

        for image in soup.find_all("img"):

            src = image.get("data-src") or image.get("src") or ""
            alt = (image.get("alt") or "").strip()
            path = src.split("?")[0].lower()

            if (
                "logo" not in (alt + path).lower()
                and path.endswith((".jpg", ".jpeg", ".png", ".webp"))
            ):
                images.append({"src": urljoin(url, src), "alt": alt or title})

        # No photo found: use the page's preview image
        preview = soup.find("meta", property="og:image")
        if not images and preview and "logo" not in preview.get("content", "logo").lower():
            images.append({"src": urljoin(url, preview["content"]), "alt": title})

        # Prepare structured data
        page_data = {
            "source_url": url,
            "page_title": title,
            "headings": headings,
            "paragraphs": paragraphs,
            "content": content,
            "images": images,
            "collected_at": datetime.now().isoformat()
        }

        return page_data

    except requests.exceptions.RequestException as error:

        print("Collection error:", error)
        return None

    except Exception as error:

        print("Unexpected error:", error)
        return None


# --------------------------------
# 4. SAVE DATA AS JSON
# --------------------------------

def save_website_data(data):

    if not data:
        return

    url_path = urlparse(
        data["source_url"]
    ).path.strip("/")

    filename = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        url_path
    )

    if not filename:
        filename = "homepage"

    filepath = os.path.join(
        OUTPUT_DIR,
        filename + ".json"
    )

    with open(
        filepath,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Successfully saved:", filepath)


# --------------------------------
# 5. COLLECT MULTIPLE WEBPAGES
# --------------------------------

def collect_multiple_pages(url_list):

    for url in url_list:

        data = collect_website_data(url)

        if data:
            save_website_data(data)

        # Wait before requesting next page
        time.sleep(2)


# --------------------------------
# 6. MAIN PROGRAM
# --------------------------------

if __name__ == "__main__":

    urls = [

        "https://www.motherson.com/",

        "https://www.motherson.com/company",

        "https://www.motherson.com/company/business-divisions",

        "https://www.motherson.com/company/sustainability-and-global-citizenship",

        "https://www.motherson.com/performance/investors-in-motherson",

        "https://www.motherson.com/people/careers-and-internships"

    ]

    collect_multiple_pages(urls)

    print("\nData collection completed!")