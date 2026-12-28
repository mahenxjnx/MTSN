"""Run: python -m streamlit run streamlit_app.py"""
import json

import altair as alt
import pandas as pd
import pymupdf
import streamlit as st

from src.config import PDF_DATA_DIR, WEBSITE_DATA_DIR
from src.rag_engine import conversation_history, generate_answer

st.set_page_config(page_title="Motherson IQ", page_icon="🔎", layout="centered")
st.title("Motherson :red[IQ]")
st.caption("Answers from Motherson's website and reports, with sources.")

EXAMPLES = [
    "What are the business divisions?",
    "Compare revenue in Q2 FY27 and Q2 FY26",
    "What is the capex guidance for FY27?",
    "Which countries does Motherson operate in?",
]


def show_chart(chart):
    try:
        rows = [
            {"label": label, "series": s["name"], "value": value}
            for s in chart["series"]
            for label, value in zip(chart["labels"], s["values"])
        ]
        base = alt.Chart(pd.DataFrame(rows), title=chart["title"])
        mark = (base.mark_line(point=True) if chart["type"] == "line"
                else base.mark_bar())
        encoding = {"x": alt.X("label:N", sort=None, title=None),
                    "y": alt.Y("value:Q", title=None),
                    "color": alt.Color("series:N", title=None)}
        if chart["type"] != "line":
            encoding["xOffset"] = "series:N"
        graph = mark.encode(**encoding)
        labels = base.mark_text(dy=-8).encode(
            **{k: v for k, v in encoding.items() if k != "color"},
            text=alt.Text("value:Q", format=",.1f"))
        st.altair_chart(graph + labels, use_container_width=True)

        # Change from the first period to the last
        if chart["type"] == "line" or len(chart["labels"]) == 2:
            for s in chart["series"]:
                first, last = s["values"][0], s["values"][-1]
                if first and "%" not in chart["title"]:
                    st.caption(f"{s['name']}: {(last - first) / abs(first):+.1%} "
                               f"from {chart['labels'][0]} to {chart['labels'][-1]}")
    except (KeyError, TypeError, ValueError):
        st.caption("The chart could not be drawn.")


def show_photos(answer, sources):
    # Pages the answer cites come first
    ordered = sorted(sources, key=lambda s: f"{s['source_id']}]" not in answer)
    photos = {}
    for source in ordered:
        path = WEBSITE_DATA_DIR / source["file"]
        if path.suffix == ".json" and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            for image in data.get("images", [])[:2]:
                caption = image["alt"]
                if caption.strip().lower() in ("thumbnail", "image", "banner", ""):
                    caption = source["title"]
                photos[image["src"]] = caption
    chosen = list(photos.items())[:3]
    if chosen:
        for column, (src, caption) in zip(st.columns(len(chosen)), chosen):
            column.image(src, caption=caption)


def show_pages(pages):
    pdfs = {p.stem + ".txt": p for p in PDF_DATA_DIR.rglob("*.pdf")}
    for item in pages:
        if item["file"] in pdfs:
            with pymupdf.open(pdfs[item["file"]]) as doc:
                if 1 <= item["page"] <= len(doc):
                    png = doc[item["page"] - 1].get_pixmap(dpi=90).tobytes("png")
                    st.image(png, caption=f"{item['file'][:-4]}, page {item['page']}")


def show(reply):
    answer, sources, charts, pages = reply
    st.markdown(answer.replace("$", "\\$"))
    if show_images:
        show_photos(answer, sources)
    for chart in (charts if show_graphs else []):
        with st.container(border=True):
            show_chart(chart)

    if show_images and pages:
        with st.expander("Report pages"):
            show_pages(pages)
    with st.expander("Sources"):
        seen = set()
        for s in sources:
            if s["file"] in seen:
                continue
            seen.add(s["file"])
            url = s.get("metadata", {}).get("source_url")
            name = f"[{s['title']}]({url})" if url else s["title"]
            st.markdown(f"**{s['source_id']}** · {name}")


history = st.session_state.setdefault("history", [])

with st.sidebar:
    st.header("Options")
    show_graphs = st.toggle("Graphs", True)
    show_images = st.toggle("Photos and report pages", True)
    if st.button("Clear chat", use_container_width=True):
        history.clear()
        conversation_history.clear()
    if history:
        st.download_button(
            "Download chat",
            "\n\n".join(f"## {q}\n\n{r[0]}" for q, r in history),
            "motherson_iq_chat.md",
            use_container_width=True,
        )
    reports = sorted(p.stem for p in PDF_DATA_DIR.rglob("*.pdf"))
    web_pages = len(list(WEBSITE_DATA_DIR.glob("*.json")))
    left, right = st.columns(2)
    left.metric("Reports", len(reports))
    right.metric("Web pages", web_pages)
    with st.expander("Indexed reports"):
        for report in reports:
            st.caption(report.replace("_", " "))

clicked = None
if not history:
    st.write("Try one of these:")
    for column, pair in zip(st.columns(2), (EXAMPLES[:2], EXAMPLES[2:])):
        for example in pair:
            if column.button(example, use_container_width=True):
                clicked = example

for question, reply in history:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        show(reply)

question = st.chat_input("Ask about Motherson") or clicked
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching reports and pages..."):
                reply = generate_answer(question)
        except Exception as error:
            st.error(f"Could not get an answer: {error}")
        else:
            history.append((question, reply))
            st.rerun()