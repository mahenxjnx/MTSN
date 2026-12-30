import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
import pymupdf
from google import genai
from google.genai import types

from src.retrieval_engine import RetrievalEngine


# --------------------------------
# 1. LOAD GEMINI API KEY
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your .env file."
    )


# --------------------------------
# 2. INITIALIZE GEMINI
# --------------------------------

client = genai.Client(api_key=api_key)

MODEL_NAME = os.getenv("LLM_MODEL", "gemini-3.8-flash")
BACKUP_MODEL = "gemini-3.5-flash-lite"  # used if the main model fails


# --------------------------------
# 3. INITIALIZE RETRIEVAL ENGINE
# --------------------------------

retriever = RetrievalEngine(top_k=15)

# --------------------------------
# 4.CONVERSATION MEMORY
# --------------------------------

conversation_history = []


# --------------------------------
# 5. RAG ENGINE
# --------------------------------

# Legal and cookie pages carry no company information
JUNK_PAGES = ("cookie", "privacy", "terms", "disclaimer")


def add_full_pages(results, top=5, limit=8):
    """Drop junk pages and add the rest of each highly ranked web page."""
    def name(item):
        return item.get("metadata", {}).get("source_file", "").lower()

    results = [r for r in results
               if not any(word in name(r) for word in JUNK_PAGES)]
    seen = {r.get("chunk_id") for r in results}
    pages = {name(r) for r in results[:top] if name(r).endswith(".json")}
    for page in pages:
        siblings = [c for c in retriever.chunks if name(c) == page]
        results += [c for c in siblings[:limit]
                    if c.get("chunk_id") not in seen]
    return results


# Gemini must fill every field, so it cannot stop after one sentence
def obj(**fields):
    return {"type": "OBJECT", "properties": fields, "required": list(fields)}


def array(items):
    return {"type": "ARRAY", "items": items}


TEXT = {"type": "STRING"}
CHART = obj(type=TEXT, title=TEXT, labels=array(TEXT),
            series=array(obj(name=TEXT, values=array({"type": "NUMBER"}))))
SCHEMA = obj(
    summary=TEXT,
    items=array(obj(name=TEXT, detail=TEXT, source=TEXT)),
    charts=array(CHART),
    pages=array(obj(source=TEXT, page={"type": "INTEGER"}))
)


def standalone(question):
    """Turn a follow-up such as "and in Q1?" into a full question."""
    if not conversation_history:
        return question
    past = "\n".join(
        f"Q: {item['question']}\nA: {item['answer'][:300]}"
        for item in conversation_history)
    try:
        reply = client.models.generate_content(
            model=BACKUP_MODEL,
            contents="Rewrite the last question so it makes sense on its own. "
                     "If it already does, repeat it unchanged. Return only "
                     f"the question.\n\nEarlier:\n{past}\n\nLast: {question}")
        return reply.text.strip() or question
    except Exception:
        return question


def numbers(text):
    """Every number in the text, rounded to one decimal."""
    return {round(float(n.replace(",", "")), 1)
            for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def whole_numbers(values):
    return values | {float(round(v)) for v in values}


def named_document_chunks(query, limit=10):
    """Opening chunks of any report the question names."""
    asked = re.sub(r"[^a-z0-9]", "", query.lower())
    found = {}
    for chunk in retriever.chunks:
        name = chunk.get("metadata", {}).get("source_file", "")
        if not name.endswith(".txt"):
            continue
        title = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name[:-4])
        words = [w for w in re.findall(r"[a-z]+", title.lower())
                 if w not in ("samil", "motherson", "final", "on", "for", "of")]
        if words and all(w in asked for w in words):
            found.setdefault(name, []).append(chunk)
    def figures(chunk):
        text = chunk.get("text", "")
        return (len(re.findall("revenue|ebitda", text, re.I)) > 0,
                len(re.findall(r"\d,\d{3}", text)))

    picked = []
    for chunks in list(found.values())[:2]:
        picked += chunks[:limit]
        picked += sorted(chunks[limit:], key=figures, reverse=True)[:5]
    return picked


def slide_images(results, limit=3):
    """Pictures of the best-ranked PDF pages, so charts are read as drawn."""
    pdfs = {p.stem: p for p in (BASE_DIR / "data" / "raw" / "pdfs").rglob("*.pdf")}
    pages = []
    for result in results:
        match = re.match(r"--- Page (\d+) --- \[(.+?)\]", result["text"])
        if match and match[2] in pdfs and (match[2], int(match[1])) not in pages:
            pages.append((match[2], int(match[1])))

    parts = []
    for name, number in pages[:limit]:
        with pymupdf.open(pdfs[name]) as doc:
            png = doc[number - 1].get_pixmap(dpi=80).tobytes("png")
        parts.append(f"Image of page {number} of {name}:")
        parts.append(types.Part.from_bytes(data=png, mime_type="image/png"))
    return parts


def generate_answer(question):

    print("\nRetrieving relevant information...")

    # Retrieve relevant chunks from FAISS
    search_text = standalone(question)
    results = retriever.hybrid_search(search_text)

    # Also fetch passages with figures, so there is something to graph
    seen = {r["chunk_id"] for r in results}
    results += [r for r in retriever.hybrid_search(
        search_text + " revenue EBITDA growth Rs crores", top_k=5)
        if r["chunk_id"] not in seen]

    seen = {r["chunk_id"] for r in results}
    results = [c for c in named_document_chunks(search_text)
               if c["chunk_id"] not in seen] + results

    # Filter out weakly relevant results
    results = add_full_pages(results)

    # No score cut-off: the model says when the sources lack the answer
    if not results:
      return (
         "I could not find sufficiently relevant information "
         "in the available Motherson documents."
      ), [], None, []
# ------------------------------------
# 6. PREPARE CONTEXT WITH SOURCE IDs
# ------------------------------------

    context = ""
    sources = []

    for i, result in enumerate(results, start=1):

        metadata = result["metadata"]

        source_id = f"S{i}"

        source_title = metadata.get("title", "Unknown")
        source_file = metadata.get("source_file", "Unknown")

        sources.append({
            "source_id": source_id,
            "title": source_title,
            "file": source_file,
            "chunk_id": result["chunk_id"],
            "similarity_score": result.get("similarity_score", 0),
            "metadata": metadata,
            "text": result["text"]
        })

        context += f"""
    [{source_id}]
    Title: {source_title}
    File: {source_file}
    Chunk ID: {result["chunk_id"]}

    Content:
    {result["text"]}

    --------------------------------
        """

    # --------------------------------
    # 7. CREATE PROMPT
    # --------------------------------

    # Prepare previous conversation for context
    history_context = ""

    for item in conversation_history:
        history_context += f"""
Previous Question: {item['question']}
Previous Answer: {item['answer']}
"""

    prompt = f"""
You are Motherson IQ, an enterprise knowledge assistant
specializing in Motherson Group.

Your task is to answer the user's question using ONLY
the information provided in the context.

STRICT INSTRUCTIONS:

1. Do not invent facts or information.
2. Facts about Motherson come only from the context. You may use
   general knowledge to explain a term (such as EBITDA). Say that it
   is a general explanation and give it no citation.
3. If the context does not contain the answer,
   clearly state that sufficient information is unavailable.
4. Provide clear, structured and easy-to-understand answers.
5. Add source citations using the exact IDs provided,
   such as [S1], [S2] and [S3].
6. Place citations immediately after the statements they support.
7. Do not create or modify source IDs.
8. Only cite sources that support the information.

ANSWER STYLE:
- Talk like a helpful, knowledgeable colleague: answer first, then
  add only the context that helps. Never write "In everyday words"
  or restate the same fact in the summary and the items.
- Match the length to the question: short for a simple fact, fuller
  for "why", "how" or "compare".
- If only part of the answer is available, give that part and say what
  is missing. If the question is unclear, state how you read it.
- Reply naturally to greetings and thanks, with no items or citations.
- Start with a direct answer in 1 to 2 sentences.
- Then give one "- " line for EVERY item in that answer, with what it
  is or does. Never name a few examples and stop. If the context gives
  a total count, list all you can find and say if any are missing.
- Give every figure its unit and period. Use consolidated figures
  unless standalone is asked for, and prefer the latest report.
- Explain why a figure changed when the context gives the reason.
- Write plain English. Do not repeat a point or add filler.
- If a report is named, summarise what it says and its key figures.
  Never list download links or file sizes.
- The question may have spelling mistakes; answer what was meant.
- If the question is only a word or a topic, explain what the context
  says about it, naming the specific products, places and facts.
- For a figure, compare it with the previous quarter and the same
  quarter last year when the context has them, and give the change.
- Add stated guidance or outlook if relevant. Never forecast yourself.
  If a period is not in the context, say it is not available.

Return "summary" (the direct answer) and "items". "items" holds one
entry per thing the answer covers (each division, product, reason,
figure or place), with its name, a one-sentence detail from the
context and its source ID. Fill "items" whenever there is more than
one thing to explain.
Fill "charts" with up to 3 graphs whenever the context has numbers
that can be compared, even if no graph was asked for: the same figure
over several periods (bar or line), or a split by division, country or
customer (bar). Use one unit per graph, oldest period first, and copy
numbers exactly as the context writes them, without calculating.
Use [] if there are no comparable numbers.
In "pages", list up to 2 PDF pages that best show the answer, using
the "--- Page N ---" markers. Use [] if unsure.

PREVIOUS CONVERSATION:
{history_context}

CONTEXT:
{context}

Page images may follow. Read charts from the images, matching each
value to its label, and trust them over the extracted text.

USER QUESTION:
{question}

ANSWER:
"""

    # --------------------------------
    # 8. GENERATE ANSWER USING GEMINI
    # --------------------------------

    print("\nGenerating answer using Gemini...")

    images = slide_images(results)

    def ask(text):
        config = {"response_mime_type": "application/json",
                  "response_schema": SCHEMA, "temperature": 0.2}
        try:
            response = client.models.generate_content(
                model=MODEL_NAME, contents=[text, *images], config=config)
        except Exception as error:
            print(f"{MODEL_NAME} failed ({error}). Using {BACKUP_MODEL}.")
            response = client.models.generate_content(
                model=BACKUP_MODEL, contents=[text, *images], config=config)
        return response

    def wrong_figures(text):
        known = whole_numbers(numbers(context))
        return [n for n in re.findall(r"(?<![\d,])\d{1,3}(?:,\d{2,3})+(?:\.\d+)?(?!\d)", text)
                if round(float(n.replace(",", "")), 1) not in known]

    response = ask(prompt)

    # One retry when the answer has figures that are not in the sources
    wrong = wrong_figures(response.text)
    if wrong:
        print("Figures not in the sources, retrying:", wrong)
        response = ask(prompt + "\nYour last answer used figures that are "
                       f"not in the context: {', '.join(wrong)}. Answer again, "
                       "copying every figure exactly as the context writes it.")

    # Store conversation in memory
    try:
        data = json.loads(response.text)
        # A single item only repeats the summary
        items = data["items"] if len(data["items"]) > 1 else []
        lines = [
            f"- {x['name']}: {re.sub(r'[ .]*[[]S[0-9, S]+[]][ .]*$', '', x['detail'])}"
            f" [{x['source'].strip('[]')}]"
            for x in items
        ]
        answer = "\n".join([data["summary"], *lines])
    except (ValueError, KeyError, TypeError):
        data, answer = {}, response.text

    # Keep only graphs whose numbers are all in the retrieved text
    known = whole_numbers(numbers(context))

    def checked(found):
        good = []
        for chart in (found or [])[:3]:
            values = [v for s in chart["series"] for v in s["values"]]
            if len(values) > 1 and all(round(float(v), 1) in known for v in values):
                good.append(chart)
            else:
                print("Graph dropped:", chart.get("title"))
        return good

    charts = checked(data.get("charts"))

    # No graph with the answer: ask for graphs on their own
    if not charts:
        try:
            reply = client.models.generate_content(
                model=BACKUP_MODEL,
                contents="Make up to 2 graphs that help answer the question, "
                         "using only numbers copied exactly from the context. "
                         "Each graph compares 2 or more values in one unit, "
                         "across periods or categories. Never graph file sizes, "
                         "page numbers or dates. Return no graph if there is "
                         f"nothing relevant.\n\nQuestion: {search_text}"
                         f"\nContext:\n{context}",
                config={"response_mime_type": "application/json",
                        "response_schema": obj(charts=array(CHART)),
                        "temperature": 0.1})
            charts = checked(json.loads(reply.text)["charts"])
        except Exception as error:
            print("Could not make a graph:", error)

    unknown = [n for n in re.findall(r"(?<![\d,])\d{1,3}(?:,\d{2,3})+(?:\.\d+)?(?!\d)", answer)
               if round(float(n.replace(",", "")), 1) not in known]
    if unknown:
        answer += ("\n\n**Check these figures**, not found in the sources: "
                   + ", ".join(dict.fromkeys(unknown)))

    # Keep only page requests that point to a retrieved PDF
    files = {s["source_id"]: s["file"] for s in sources}
    pages = []
    for item in (data.get("pages") or [])[:2]:
        name = files.get(str(item.get("source")), "")
        if name.endswith(".txt") and isinstance(item.get("page"), int):
            pages.append({"file": name, "page": item["page"]})

    conversation_history.append({
        "question": question,
        "answer": answer
    })

    # Keep only the last 5 conversations
    if len(conversation_history) > 5:
        conversation_history.pop(0)

    return answer, sources, charts, pages


# --------------------------------
# 9. INTERACTIVE RAG CHAT
# --------------------------------

def run():

    print("\n" + "=" * 65)
    print("          MOTHERSON IQ - AI KNOWLEDGE ASSISTANT")
    print("=" * 65)

    print("\nAsk questions about Motherson Group.")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nYour question: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nThank you for using Motherson IQ!")
            break

        if not question:
            print("Please enter a valid question.")
            continue

        try:

            answer, sources, _, _ = generate_answer(question)

            print("\n" + "=" * 65)
            print("MOTHERSON IQ ANSWER")
            print("=" * 65)

            print(answer)
            print("\nSOURCES USED")
            print("-" * 65)

            for source in sources:
               print(f"[{source['source_id']}] {source['title']}")
               print(f"    File: {source['file']}")
               print(f"    Chunk ID: {source['chunk_id']}")
               print(f"    Similarity: {source['similarity_score']:.4f}")
               print()
            print("\n" + "=" * 65)

        except Exception as error:

            print("\nError generating answer:", error)


# --------------------------------
# 10. EXECUTION
# --------------------------------

if __name__ == "__main__":
    run()