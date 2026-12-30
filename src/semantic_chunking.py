import json
import re
from pathlib import Path
from datetime import datetime


class SemanticChunker:

    def __init__(
        self,
        max_words=220,
        overlap_words=40
    ):

        # Input: NLP processed JSON files
        self.input_dir = (
            Path(__file__).resolve().parent.parent
            / "data"
            / "processed"
            / "nlp"
        )

        # Output: Chunked documents
        self.output_dir = (
            self.input_dir.parent / "chunks"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.max_words = max_words
        self.overlap_words = overlap_words

        print("Semantic Chunker initialized!")
        print(f"Maximum words per chunk: {self.max_words}")
        print(f"Overlap words: {self.overlap_words}")

    # --------------------------------
    # 1. COUNT WORDS
    # --------------------------------

    def count_words(self, text):

        return len(text.split())

    # --------------------------------
    # 2. GET OVERLAPPING CONTEXT
    # --------------------------------

    def get_overlap(self, sentences):

        overlap = []
        word_count = 0

        for sentence in reversed(sentences):

            sentence_word_count = self.count_words(sentence)

            if word_count + sentence_word_count <= self.overlap_words:

                overlap.insert(0, sentence)
                word_count += sentence_word_count

            else:

                remaining = self.overlap_words - word_count

                if remaining > 0:

                    words = sentence.split()

                    overlap.insert(
                        0,
                        " ".join(words[-remaining:])
                    )

                break

        return overlap

    # --------------------------------
    # 3. SPLIT LONG SENTENCES
    # --------------------------------

    def split_long_sentence(self, sentence):

        words = sentence.split()

        if len(words) <= self.max_words:
            return [sentence]

        chunks = []

        start = 0

        while start < len(words):

            end = start + self.max_words

            chunk = " ".join(words[start:end])

            chunks.append(chunk)

            if end >= len(words):
                break

            start = end - self.overlap_words

        return chunks

    # --------------------------------
    # 4. CREATE SENTENCE-AWARE CHUNKS
    # --------------------------------

    def create_chunks(self, sentences):

        chunks = []

        current_sentences = []
        current_word_count = 0

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            sentence_words = self.count_words(sentence)

            # Handle sentences exceeding the chunk limit
            if sentence_words > self.max_words:

                if current_sentences:

                    chunks.append(
                        " ".join(current_sentences)
                    )

                    current_sentences = []
                    current_word_count = 0

                long_sentence_chunks = (
                    self.split_long_sentence(sentence)
                )

                chunks.extend(long_sentence_chunks)

                continue

            # Check whether the next sentence exceeds the limit
            if (
                current_word_count + sentence_words
                > self.max_words
            ):

                # Save the current chunk
                chunks.append(
                    " ".join(current_sentences)
                )

                # Preserve some previous context
                current_sentences = self.get_overlap(
                    current_sentences
                )

                current_word_count = sum(
                    self.count_words(item)
                    for item in current_sentences
                )

            # Add the next sentence
            current_sentences.append(sentence)

            current_word_count += sentence_words

        # Save the final remaining chunk
        if current_sentences:

            chunks.append(
                " ".join(current_sentences)
            )

        return chunks

    # --------------------------------
    # 5. LOAD NLP DOCUMENT
    # --------------------------------

    def load_document(self, file_path):

        try:

            with open(
                file_path,
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

            return data

        except Exception as error:

            print(
                f"Error loading {file_path.name}: {error}"
            )

            return None

    # --------------------------------
    # 6. PROCESS DOCUMENT
    # --------------------------------

    def process_document(self, data):

        metadata = data.get("metadata", {})

        sentences = data.get("sentences", [])

        # Fallback if sentence list is unavailable
        if not sentences:

            processed_text = data.get(
                "processed_text",
                ""
            )

            if processed_text:

                sentences = [
                    processed_text
                ]

        if not sentences:

            print("No text available for chunking.")
            return None

        # Create chunks
        chunk_texts = self.create_chunks(sentences)

        # PDFs: chunk each page on its own and label it
        parts = re.split(r"--- Page (\d+) ---", data.get("processed_text", ""))
        if len(parts) > 1:
            name = Path(metadata.get("source_file", "report")).stem
            chunk_texts = [
                f"--- Page {number} --- [{name}] {chunk}"
                for number, page in zip(parts[1::2], parts[2::2])
                for chunk in self.create_chunks(
                    re.split(r"(?<=[.!?])\s+", page.strip()))
            ]

        document_chunks = []

        source_file = metadata.get(
            "source_file",
            "unknown"
        )

        source_type = metadata.get(
            "source_type",
            "unknown"
        )

        title = metadata.get(
            "title",
            source_file
        )

        source_url = metadata.get(
            "source_url",
            ""
        )

        keywords = data.get("keywords", [])

        for index, chunk_text in enumerate(
            chunk_texts,
            start=1
        ):

            chunk_id = (
                f"{source_type}_{Path(source_file).stem}"
                f"_chunk_{index:04d}"
            )

            document_chunks.append({

                "chunk_id": chunk_id,

                "chunk_index": index,

                "text": chunk_text,

                "word_count": self.count_words(
                    chunk_text
                ),

                "character_count": len(chunk_text),

                "metadata": {

                    "source_file": source_file,

                    "source_type": source_type,

                    "source_url": source_url,

                    "title": title,

                    "keywords": keywords,

                    "processed_at": metadata.get(
                        "processed_at",
                        ""
                    )

                }

            })

        return {

            "document_metadata": {

                "source_file": source_file,

                "source_type": source_type,

                "title": title,

                "source_url": source_url,

                "chunk_count": len(document_chunks),

                "chunking_method": "sentence_aware",

                "max_words": self.max_words,

                "overlap_words": self.overlap_words,

                "chunked_at": datetime.now().isoformat()

            },

            "chunks": document_chunks

        }

    # --------------------------------
    # 7. SAVE CHUNKED DOCUMENT
    # --------------------------------

    def save_document(self, data):

        if not data:
            return

        metadata = data["document_metadata"]

        source_file = Path(
            metadata["source_file"]
        ).stem

        source_type = metadata["source_type"]

        output_filename = (
            f"{source_type}_{source_file}_chunks.json"
        )

        output_path = (
            self.output_dir / output_filename
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(
            f"Saved chunks: {output_path}"
        )

    # --------------------------------
    # 8. MAIN PIPELINE
    # --------------------------------

    def run(self):

        print("\n" + "=" * 55)

        print("MOTHERSON IQ SEMANTIC CHUNKING")

        print("=" * 55)

        # Find NLP JSON files
        files = list(
            self.input_dir.glob("*_nlp.json")
        )

        print(
            f"\nNLP documents found: {len(files)}"
        )

        if not files:

            print(
                "\nNo NLP documents found."
            )

            print(
                "Run the NLP processor first."
            )

            return

        total_documents = 0
        total_chunks = 0

        for file_path in files:

            print(
                f"\nProcessing: {file_path.name}"
            )

            # Load document
            data = self.load_document(file_path)

            if not data:
                continue

            # Create chunks
            chunked_data = self.process_document(data)

            if not chunked_data:
                continue

            # Save chunks
            self.save_document(chunked_data)

            chunk_count = chunked_data[
                "document_metadata"
            ]["chunk_count"]

            total_documents += 1
            total_chunks += chunk_count

            print(
                f"Chunks created: {chunk_count}"
            )

        # Final report
        print("\n" + "=" * 55)

        print(
            "SEMANTIC CHUNKING COMPLETED!"
        )

        print(
            f"Documents processed: {total_documents}"
        )

        print(
            f"Total chunks created: {total_chunks}"
        )

        print(
            f"Output directory: {self.output_dir}"
        )

        print("=" * 55)


# --------------------------------
# 9. EXECUTION
# --------------------------------

if __name__ == "__main__":

    chunker = SemanticChunker(
        max_words=220,
        overlap_words=40
    )

    chunker.run()