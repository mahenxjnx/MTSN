import json
import re
from pathlib import Path
from datetime import datetime
from collections import Counter

import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import PROCESSED_DATA_DIR


class NLPProcessor:

    def __init__(self):

        # --------------------------------
        # 1. DIRECTORY CONFIGURATION
        # --------------------------------

        self.website_dir = (
            PROCESSED_DATA_DIR.parent / "raw" / "website"
        )

        self.pdf_dir = PROCESSED_DATA_DIR

        self.output_dir = PROCESSED_DATA_DIR / "nlp"

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # --------------------------------
        # 2. LOAD SPACY MODEL
        # --------------------------------

        try:
            self.nlp = spacy.load("en_core_web_sm")

        except OSError:
            raise RuntimeError(
                "spaCy model missing. Run:\n"
                "python -m spacy download en_core_web_sm"
            )

        print("NLP Processor initialized successfully!")

    # --------------------------------
    # 3. TEXT CLEANING
    # --------------------------------

    def clean_text(self, text):

        if not isinstance(text, str):
            return ""

        # Remove the site menu and the cookie banner
        text = re.sub(r"(?s)^.{0,200}?AI Search menu", " ", text)
        text = re.sub(r"(?s)(✕ × )?We use functional, analytical.*$", " ", text)

        # Remove URLs
        text = re.sub(
            r"https?://\S+|www\.\S+",
            " ",
            text
        )

        # Remove email addresses
        text = re.sub(
            r"\S+@\S+\.\S+",
            " ",
            text
        )

        # Remove HTML tags
        text = re.sub(
            r"<[^>]+>",
            " ",
            text
        )

        # Normalize whitespace
        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()

    # --------------------------------
    # 4. TOKENIZATION
    # --------------------------------

    def tokenize_text(self, doc):

        tokens = []

        for token in doc:

            if (
                not token.is_space
                and not token.is_punct
            ):
                tokens.append(token.text)

        return tokens

    # --------------------------------
    # 5. STOPWORD REMOVAL
    # --------------------------------

    def remove_stopwords(self, doc):

        words = []

        for token in doc:

            if (
                not token.is_stop
                and not token.is_punct
                and not token.is_space
                and token.is_alpha
            ):
                words.append(
                    token.lemma_.lower()
                )

        return words

    # --------------------------------
    # 6. SENTENCE SEGMENTATION
    # --------------------------------

    def extract_sentences(self, doc):

        sentences = []

        for sentence in doc.sents:

            sentence_text = sentence.text.strip()

            if sentence_text:
                sentences.append(sentence_text)

        return sentences

    # --------------------------------
    # 7. NAMED ENTITY RECOGNITION
    # --------------------------------

    def extract_entities(self, doc):

        entities = []

        for entity in doc.ents:

            entities.append({

                "text": entity.text,

                "label": entity.label_,

                "description": spacy.explain(
                    entity.label_
                )

            })

        return entities

    # --------------------------------
    # 8. DOCUMENT STATISTICS
    # --------------------------------

    def document_statistics(
        self,
        original_text,
        tokens,
        filtered_words,
        sentences
    ):

        return {

            "character_count": len(original_text),

            "word_count": len(tokens),

            "filtered_word_count": len(filtered_words),

            "sentence_count": len(sentences),

            "unique_words": len(
                set(filtered_words)
            ),

            "average_sentence_length": round(
                len(tokens) / max(len(sentences), 1),
                2
            )

        }

    # --------------------------------
    # 9. LOAD DOCUMENTS
    # --------------------------------

    def load_documents(self):

        documents = []

        # --------------------------------
        # LOAD WEBSITE JSON FILES
        # --------------------------------

        print("\nLoading website documents...")

        if self.website_dir.exists():

            for file_path in self.website_dir.rglob("*.json"):

                try:

                    with open(
                        file_path,
                        "r",
                        encoding="utf-8"
                    ) as file:

                        data = json.load(file)

                    if not isinstance(data, dict):
                        continue

                    content = data.get("content", "")

                    if not content:
                        paragraphs = data.get("paragraphs", [])

                        if isinstance(paragraphs, list):
                            content = " ".join(
                                str(item) for item in paragraphs
                            )

                    if not content:
                        content = data.get("full_text", "")

                    if not isinstance(content, str) or not content.strip():

                        print(
                            f"Skipping empty website file: {file_path.name}"
                        )

                        continue

                    documents.append({

                        "source_file": file_path.name,

                        "source_type": "website",

                        "source_url": data.get(
                            "source_url", ""
                        ),

                        "title": data.get(
                            "page_title",
                            data.get("title", file_path.stem)
                        ),

                        "text": content

                    })

                    print(
                        "Loaded website:",
                        file_path.name
                    )

                except Exception as error:

                    print(
                        f"Error loading {file_path.name}: {error}"
                    )

        else:

            print(
                f"Website directory not found: {self.website_dir}"
            )

        # --------------------------------
        # LOAD EXTRACTED PDF TEXT FILES
        # --------------------------------

        print("\nLoading PDF documents...")

        if self.pdf_dir.exists():

            for file_path in self.pdf_dir.glob("*.txt"):

                try:

                    text = file_path.read_text(
                        encoding="utf-8"
                    )

                    if not text.strip():

                        print(
                            f"Skipping empty PDF text: {file_path.name}"
                        )

                        continue

                    documents.append({

                        "source_file": file_path.name,

                        "source_type": "pdf",

                        "source_url": "",

                        "title": file_path.stem,

                        "text": text

                    })

                    print(
                        "Loaded PDF:",
                        file_path.name
                    )

                except Exception as error:

                    print(
                        f"Error loading {file_path.name}: {error}"
                    )

        else:

            print(
                f"PDF directory not found: {self.pdf_dir}"
            )

        return documents

    # --------------------------------
    # 10. PROCESS SINGLE DOCUMENT
    # --------------------------------

    def process_document(self, document):

        original_text = document["text"]

        cleaned_text = self.clean_text(
            original_text
        )

        if not cleaned_text:
            return None

        # Run spaCy NLP pipeline
        doc = self.nlp(cleaned_text)

        # Tokenization
        tokens = self.tokenize_text(doc)

        # Stopword removal and lemmatization
        filtered_words = self.remove_stopwords(doc)

        # Sentence segmentation
        sentences = self.extract_sentences(doc)

        # Named entity recognition
        entities = self.extract_entities(doc)

        # Word frequency
        word_frequency = Counter(filtered_words)

        most_common_words = [

            {
                "word": word,
                "frequency": frequency
            }

            for word, frequency in word_frequency.most_common(20)

        ]

        # Document statistics
        statistics = self.document_statistics(
            original_text,
            tokens,
            filtered_words,
            sentences
        )

        return {

            "metadata": {

                "source_file": document["source_file"],

                "source_type": document["source_type"],

                "source_url": document["source_url"],

                "title": document["title"],

                "processed_at": datetime.now().isoformat()

            },

            "processed_text": cleaned_text,

            "sentences": sentences,

            "tokens": tokens,

            "filtered_tokens": filtered_words,

            "named_entities": entities,

            "word_frequency": most_common_words,

            "statistics": statistics,

            "keywords": []

        }

    # --------------------------------
    # 11. TF-IDF KEYWORD EXTRACTION
    # --------------------------------

    def extract_keywords(self, processed_documents):

        if not processed_documents:
            return

        texts = [

            " ".join(item["filtered_tokens"])

            for item in processed_documents

        ]

        if not any(text.strip() for text in texts):
            print("No usable text for keyword extraction.")
            return

        vectorizer = TfidfVectorizer(

            max_features=5000,

            ngram_range=(1, 2),

            min_df=1,

            max_df=1.0

        )

        try:

            matrix = vectorizer.fit_transform(texts)

            feature_names = vectorizer.get_feature_names_out()

            for index, item in enumerate(processed_documents):

                scores = matrix[index].toarray().flatten()

                top_indices = scores.argsort()[::-1][:15]

                keywords = []

                for keyword_index in top_indices:

                    score = float(
                        scores[keyword_index]
                    )

                    if score <= 0:
                        continue

                    keywords.append({

                        "keyword": feature_names[keyword_index],

                        "score": round(score, 4)

                    })

                item["keywords"] = keywords

        except ValueError as error:

            print(
                "TF-IDF error:",
                error
            )

    # --------------------------------
    # 12. SAVE PROCESSED DOCUMENTS
    # --------------------------------

    def save_document(self, data):

        if not data:
            return

        filename = Path(
            data["metadata"]["source_file"]
        ).stem

        source_type = data["metadata"]["source_type"]

        output_path = self.output_dir / (
            f"{source_type}_{filename}_nlp.json"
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
            "Saved NLP output:",
            output_path
        )

    # --------------------------------
    # 13. MAIN NLP PIPELINE
    # --------------------------------

    def run(self):

        print("\n" + "=" * 55)

        print("MOTHERSON IQ NLP PROCESSING")

        print("=" * 55)

        # Load documents
        documents = self.load_documents()

        print(
            f"\nTotal documents loaded: {len(documents)}"
        )

        if not documents:

            print(
                "\nNo documents found for NLP processing."
            )

            print(
                "Check website JSON and extracted PDF text directories."
            )

            return

        processed_documents = []

        # Process each document
        for document in documents:

            print(
                "\nProcessing:",
                document["source_file"]
            )

            try:

                result = self.process_document(
                    document
                )

                if result:

                    processed_documents.append(result)

                    print(
                        "NLP processing successful!"
                    )

                else:

                    print(
                        "Empty document. Skipping."
                    )

            except Exception as error:

                print(
                    "Processing error:",
                    error
                )

        # Extract TF-IDF keywords
        print(
            "\nExtracting TF-IDF keywords..."
        )

        self.extract_keywords(
            processed_documents
        )

        # Save NLP results
        print(
            "\nSaving NLP results..."
        )

        for result in processed_documents:

            try:

                self.save_document(result)

            except Exception as error:

                print(
                    "Error saving document:",
                    error
                )

        # Final report
        print("\n" + "=" * 55)

        print(
            "NLP PROCESSING COMPLETED!"
        )

        print(
            "Total documents loaded:",
            len(documents)
        )

        print(
            "Total documents processed:",
            len(processed_documents)
        )

        print(
            "Output directory:",
            self.output_dir
        )

        print("=" * 55)


# --------------------------------
# 14. EXECUTION
# --------------------------------

if __name__ == "__main__":

    processor = NLPProcessor()

    processor.run()