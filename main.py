"""python main.py  -> crawl the site and rebuild the search index"""
from src.crawler import crawl
from src.pdf_extraction import PDFExtractor
from src.nlp_processing import NLPProcessor
from src.semantic_chunking import SemanticChunker
from src.embedding_generator import EmbeddingGenerator


def main():
    crawl(max_pages=50)
    PDFExtractor().run()
    NLPProcessor().run()
    SemanticChunker().run()
    EmbeddingGenerator().run()


if __name__ == "__main__":
    main()