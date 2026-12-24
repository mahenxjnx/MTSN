
import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer


class RetrievalEngine:

    def __init__(self, top_k=5):

        # --------------------------------
        # 1. CONFIGURATION
        # --------------------------------

        self.base_dir = (
            Path(__file__).resolve().parent.parent
        )

        self.vector_dir = (
            self.base_dir / "data" / "vector_store"
        )

        self.index_path = (
            self.vector_dir / "motherson.index"
        )

        self.metadata_path = (
            self.vector_dir / "chunk_metadata.json"
        )

        self.model_name = "BAAI/bge-small-en-v1.5"

        self.top_k = top_k

        # --------------------------------
        # 2. LOAD FAISS INDEX
        # --------------------------------

        if not self.index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found: {self.index_path}\n"
                "Run embedding_generator.py first."
            )

        print("\nLoading FAISS vector index...")

        self.index = faiss.read_index(
            str(self.index_path)
        )

        # --------------------------------
        # 3. LOAD CHUNK METADATA
        # --------------------------------

        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {self.metadata_path}"
            )

        with open(
            self.metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        self.chunks = metadata.get("chunks", [])

        self.metadata_by_id = {
            chunk["vector_id"]: chunk
            for chunk in self.chunks
        }

        # Verify index and metadata alignment
        if self.index.ntotal != len(self.chunks):

            raise ValueError(
                "FAISS index and metadata counts do not match. "
                "Regenerate the embeddings."
            )

        if self.index.d != metadata.get(
            "embedding_dimension"
        ):

            raise ValueError(
                "Embedding dimensions do not match metadata."
            )

        # --------------------------------
        # 4. LOAD EMBEDDING MODEL
        # --------------------------------

        print("\nLoading embedding model...")

        self.model = SentenceTransformer(
            self.model_name
        )

        if (
            self.model.get_sentence_embedding_dimension()
            != self.index.d
        ):

            raise ValueError(
                "Loaded model dimension does not match FAISS index."
            )

        print("\nRetrieval Engine initialized!")

        print("Total indexed chunks:", self.index.ntotal)

        print("Embedding dimensions:", self.index.d)

    # --------------------------------
    # 5. GENERATE QUESTION EMBEDDING
    # --------------------------------

    def generate_query_embedding(self, query):

        query = (
            "Represent this sentence for searching "
            "relevant passages: " + query
        )

        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embedding.astype("float32")

    # --------------------------------
    # 6. SEARCH VECTOR DATABASE
    # --------------------------------

    def search(self, query, top_k=None):

        if not isinstance(query, str) or not query.strip():

            print("Please enter a valid question.")

            return []

        if self.index.ntotal == 0:
            print("Vector database is empty.")
            return []

        if top_k is None:
            top_k = self.top_k

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        top_k = min(top_k, self.index.ntotal)

        print("\nSearching relevant documents...")

        query_embedding = (
            self.generate_query_embedding(query)
        )

        # Search FAISS
        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, vector_id in zip(
            scores[0],
            indices[0]
        ):

            if vector_id == -1:
                continue

            chunk = self.metadata_by_id.get(
                int(vector_id)
            )

            if chunk is None:
                continue

            results.append({

                "vector_id": int(vector_id),

                "chunk_id": chunk.get("chunk_id", ""),

                "text": chunk.get("text", ""),

                "similarity_score": round(
                    float(score),
                    4
                ),

                "metadata": chunk.get(
                    "metadata", {}
                )

            })

        return results

    # --------------------------------
    # 7. DISPLAY SEARCH RESULTS
    # --------------------------------

    def display_results(self, results):

        print("\n" + "=" * 65)

        print("MOTHERSON IQ SEARCH RESULTS")

        print("=" * 65)

        if not results:

            print("No relevant documents found.")

            return

        for index, result in enumerate(
            results,
            start=1
        ):

            metadata = result["metadata"]

            print(f"\nRESULT {index}")

            print("-" * 65)

            print(
                "Source:",
                metadata.get("source_file", "Unknown")
            )

            print(
                "Document type:",
                metadata.get("source_type", "Unknown")
            )

            print(
                "Title:",
                metadata.get("title", "Unknown")
            )

            print(
                "Chunk ID:",
                result["chunk_id"]
            )

            print(
                "Similarity score:",
                result["similarity_score"]
            )

            print("\nRetrieved text:")

            print(result["text"])

            print("-" * 65)

    # --------------------------------
    # 8. INTERACTIVE SEARCH
    # --------------------------------

    def run(self):

        print("\n" + "=" * 65)

        print("MOTHERSON IQ SEMANTIC SEARCH")

        print("Ask questions about Motherson's documents.")

        print("Type 'exit' to stop.")

        print("=" * 65)

        while True:

            query = input(
                "\nEnter your question: "
            ).strip()

            if query.lower() in ["exit", "quit"]:

                print("\nExiting Motherson IQ Search.")

                break

            if not query:

                print("Please enter a question.")

                continue

            try:

                results = self.search(query)

                self.display_results(results)

            except Exception as error:

                print(
                    "\nSearch error:",
                    error
                )


# --------------------------------
# 9. EXECUTION
# --------------------------------

if __name__ == "__main__":

    

    engine = RetrievalEngine(
        top_k=5
    )

    engine.run()
