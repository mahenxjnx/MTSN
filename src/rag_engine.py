import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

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

MODEL_NAME = "gemini-3.5-flash-lite"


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
    chart={**CHART, "nullable": True},
    pages=array(obj(source=TEXT, page={"type": "INTEGER"}))
)


def generate_answer(question):

    print("\nRetrieving relevant information...")

    # Retrieve relevant chunks from FAISS
    results = retriever.hybrid_search(question)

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
2. Do not use outside knowledge.
3. If the context does not contain the answer,
   clearly state that sufficient information is unavailable.
4. Provide clear, structured and easy-to-understand answers.
5. Add source citations using the exact IDs provided,
   such as [S1], [S2] and [S3].
6. Place citations immediately after the statements they support.
7. Do not create or modify source IDs.
8. Only cite sources that support the information.

ANSWER STYLE:
- Start with a direct answer in 1 to 2 sentences.
- Then give one "- " line for EVERY item in that answer, with what it
  is or does. Never name a few examples and stop. If the context gives
  a total count, list all you can find and say if any are missing.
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
Add a chart only for two or more comparable numbers in one unit.
In "pages", list up to 2 PDF pages that best show the answer, using
the "--- Page N ---" markers. Use [] if unsure.

PREVIOUS CONVERSATION:
{history_context}

CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    # --------------------------------
    # 8. GENERATE ANSWER USING GEMINI
    # --------------------------------

    print("\nGenerating answer using Gemini...")

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={"response_mime_type": "application/json",
                "response_schema": SCHEMA}
    )

    # Store conversation in memory
    try:
        data = json.loads(response.text)
        lines = [
            f"- {x['name']}: {x['detail']} [{x['source'].strip('[]')}]"
            for x in data["items"]
        ]
        answer = "\n".join([data["summary"], *lines])
    except (ValueError, KeyError, TypeError):
        data, answer = {}, response.text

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

    return answer, sources, data.get("chart"), pages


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