import pymupdf
from pathlib import Path

from src.config import PDF_DATA_DIR, PROCESSED_DATA_DIR


def page_text(page):
    """Page text, repairing fonts whose letters are shifted by 29."""
    lines = [
        line["spans"]
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", [])
    ]

    # Only a broken font has the control character \x03 in place of a space
    broken = {s["font"] for spans in lines for s in spans if "\x03" in s["text"]}

    def repair(span):
        if span["font"] not in broken:
            return span["text"]
        return "".join(
            chr(ord(c) + 29) if 3 <= ord(c) <= 97 else c
            for c in span["text"]
        )

    return "\n".join("".join(repair(s) for s in spans) for spans in lines)


class PDFExtractor:

    def __init__(self):
        self.input_dir = PDF_DATA_DIR
        self.output_dir = PROCESSED_DATA_DIR

        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_pdf(self, pdf_path):
        try:
            document = pymupdf.open(pdf_path)

            extracted_pages = []

            print(f"Total pages: {len(document)}")

            for page_number, page in enumerate(document, start=1):
                text = page_text(page)

                if text.strip():
                    extracted_pages.append(
                        f"\n--- Page {page_number} ---\n{text}"
                    )

            document.close()

            extracted_text = "\n".join(extracted_pages)

            print(f"Characters extracted: {len(extracted_text)}")

            return extracted_text

        except Exception as error:
            print(f"Error extracting {pdf_path.name}: {error}")
            return None

    def save_text(self, pdf_path, extracted_text):
        output_path = self.output_dir / f"{pdf_path.stem}.txt"

        output_path.write_text(
            extracted_text,
            encoding="utf-8"
        )

        print(f"Saved successfully: {output_path}")

    def run(self):
        print("\n" + "=" * 50)
        print("MOTHERSON IQ PDF EXTRACTION")
        print("=" * 50)

        print(f"\nInput folder: {self.input_dir}")
        print(f"Output folder: {self.output_dir}")

        pdf_files = list(self.input_dir.rglob("*.pdf"))

        print(f"\nPDF files detected: {len(pdf_files)}")

        if not pdf_files:
            print("\nNo PDFs found!")
            print("Place your PDF files inside data/raw/pdfs/")
            return

        successful = 0
        failed = 0

        for pdf_path in pdf_files:
            print(f"\nProcessing: {pdf_path.name}")

            extracted_text = self.extract_pdf(pdf_path)

            if extracted_text and extracted_text.strip():
                self.save_text(pdf_path, extracted_text)
                successful += 1
            else:
                print("No readable text found. This PDF may be scanned.")
                failed += 1

        print("\n" + "=" * 50)
        print("PDF EXTRACTION COMPLETED")
        print(f"Successful: {successful}")
        print(f"Failed/empty: {failed}")
        print(f"Output directory: {self.output_dir}")
        print("=" * 50)


if __name__ == "__main__":
    extractor = PDFExtractor()
    extractor.run()