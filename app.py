import json
from pathlib import Path

import pymupdf
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response

from src.config import PDF_DATA_DIR, WEBSITE_DATA_DIR
from src.rag_engine import generate_answer

app = FastAPI(title="Motherson IQ")
PAGE = Path(__file__).parent / "static" / "index.html"

@app.get("/")
def home():
    return FileResponse(PAGE)


@app.get("/api/search")
def search(q: str = Query(min_length=2, max_length=300)):
    try:
        answer, sources, chart, pages = generate_answer(q)
    except Exception as error:
        answer, sources = f"Could not get an answer: {error}", []
        chart, pages = None, []
    return {"answer": answer, "results": sources,
            "chart": chart, "pages": pages,
            "photos": website_photos(sources)}


def website_photos(sources, limit=3):
    """Photos from the web pages used as sources, best source first."""
    photos = {}
    for source in sources:
        path = WEBSITE_DATA_DIR / source["file"]
        if path.suffix == ".json" and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            for image in data.get("images", [])[:2]:
                photos[image["src"]] = image
    return list(photos.values())[:limit]


@app.get("/page")
def page_image(file: str, page: int = Query(ge=1)):
    """One PDF page as a picture."""
    pdfs = {p.stem + ".txt": p for p in PDF_DATA_DIR.rglob("*.pdf")}
    if file not in pdfs:
        raise HTTPException(404)
    with pymupdf.open(pdfs[file]) as doc:
        if page > len(doc):
            raise HTTPException(404)
        png = doc[page - 1].get_pixmap(dpi=90).tobytes("png")
    return Response(png, media_type="image/png")