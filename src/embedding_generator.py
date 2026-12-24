
import json
from pathlib import Path
from datetime import datetime

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:

    def __init__(self):

        # --------------------------------
        # 1. DIRECTORY CONFIGURATION
        # --------------------------------

        self.base_dir = (
            Path(__file__).resolve().parent.parent
        )

        self.input_dir = (
            self.base_dir
            / "data"
            / "processed"
            / "chunks"
        )

        self.output_dir = (
            self.base_dir
            / "data"
            / "vector_store"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # --------------------------------
        # 2. MODEL CONFIGURATION
        # --------------------------------

        self.model_name = "BAAI/bge-small-en-v1.5"

        print("\nLoading embedding model...")

        self.model = SentenceTransformer(
            self.model_name
        )

        self.embedding_dimension = (
            self.model.get_sentence_embedding_dimension()
        )

        print("Embedding model loaded successfully!")

        print(
            "Embedding dimensions:",
            self.embedding_dimension
        )

    # --------------------------------
    # 3. LOAD CHUNKED DOCUMENTS
    # --------------------------------

    def load_chunks(self):

        all_chunks = []

        files = list(
            self.input_dir.glob("*_chunks.json")
        )

        print(
            f"\nChunk files found: {len(files)}"
        )

        if not files:
            print("No chunk files found.")
            return []

        for file_path in files:

            print(
                f"\nLoading: {file_path.name}"
            )

            try:

                with open(
                    file_path,
                    "r",
                    encoding="utf-8"
                ) as file:

                    data = json.load(file)

                chunks = data.get("chunks", [])

                for chunk in chunks:

                    text = chunk.get("text", "").strip()

                    if not text:
                        continue

                    all_chunks.append({

                        "chunk_id": chunk.get(
                            "chunk_id",
                            f"{file_path.stem}_{len(all_chunks)}"
                        ),

                        "text": text,

                        "metadata": chunk.get(
                            "metadata", {}
                        ),

                        "chunk_index": chunk.get(
                            "chunk_index", 0
                        ),

                        "source_json": file_path.name

                    })

                print(
                    f"Loaded {len(chunks)} chunks."
                )

            except Exception as error:

                print(
                    f"Error loading {file_path.name}: {error}"
                )

        print(
            f"\nTotal valid chunks: {len(all_chunks)}"
        )

        return all_chunks

    # --------------------------------
    # 4. GENERATE EMBEDDINGS
    # --------------------------------

    def generate_embeddings(self, chunks):

        if not chunks:
            return None

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        print("\nGenerating embeddings...")

        embeddings = self.model.encode(

            texts,

            batch_size=32,

            show_progress_bar=True,

            convert_to_numpy=True,

            normalize_embeddings=True

        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        print(
            "\nEmbedding generation completed!"
        )

        print(
            "Embedding matrix shape:",
            embeddings.shape
        )

        return embeddings

    # --------------------------------
    # 5. CREATE FAISS INDEX
    # --------------------------------

    def create_vector_index(self, embeddings):

        if embeddings is None or len(embeddings) == 0:
            return None

        print("\nCreating FAISS vector index...")

        dimension = embeddings.shape[1]

        # Inner product on normalized vectors
        # is equivalent to cosine similarity.

        index = faiss.IndexFlatIP(dimension)

        index.add(embeddings)

        print(
            "FAISS index created successfully!"
        )

        print(
            "Vectors stored:",
            index.ntotal
        )

        return index

    # --------------------------------
    # 6. SAVE VECTOR INDEX
    # --------------------------------

    def save_index(self, index):

        if index is None:
            return

        index_path = (
            self.output_dir / "motherson.index"
        )

        faiss.write_index(
            index,
            str(index_path)
        )

        print(
            f"Vector index saved: {index_path}"
        )

    # --------------------------------
    # 7. SAVE CHUNK METADATA
    # --------------------------------

    def save_metadata(self, chunks):

        metadata_path = (
            self.output_dir / "chunk_metadata.json"
        )

        metadata = {

            "model_name": self.model_name,

            "embedding_dimension": self.embedding_dimension,

            "total_chunks": len(chunks),

            "created_at": datetime.now().isoformat(),

            "chunks": [

                {
                    "vector_id": index,

                    **chunk

                }

                for index, chunk in enumerate(chunks)

            ]

        }

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(
            f"Chunk metadata saved: {metadata_path}"
        )

    # --------------------------------
    # 8. MAIN PIPELINE
    # --------------------------------

    def run(self):

        print("\n" + "=" * 55)

        print("MOTHERSON IQ EMBEDDING GENERATION")

        print("=" * 55)

        # Load chunks
        chunks = self.load_chunks()

        if not chunks:

            print(
                "\nNo chunks available for embedding."
            )

            print(
                "Run semantic chunking first."
            )

            return

        # Generate embeddings
        embeddings = self.generate_embeddings(
            chunks
        )

        if embeddings is None:
            return

        # Create FAISS index
        index = self.create_vector_index(
            embeddings
        )

        if index is None:
            return

        # Save index and metadata
        self.save_index(index)

        self.save_metadata(chunks)

        # Final report
        print("\n" + "=" * 55)

        print("EMBEDDING GENERATION COMPLETED!")

        print(
            "Total chunks embedded:",
            len(chunks)
        )

        print(
            "Embedding dimensions:",
            self.embedding_dimension
        )

        print(
            "Vector database:",
            self.output_dir
        )

        print("=" * 55)


# --------------------------------
# 9. EXECUTION
# --------------------------------

if __name__ == "__main__":

    generator = EmbeddingGenerator()

    generator.run()
