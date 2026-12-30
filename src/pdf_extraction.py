import pymupdf
from pathlib import Path

from src.config import PDF_DATA_DIR, PROCESSED_DATA_DIR


def table_text(page):
    """Table rows as sentences, so each figure keeps its row and column."""
    if "\x03" in page.get_text():  # broken font, handled by page_text only
        return ""
    lines = []
    for table in page.find_tables().tables:
        rows = [[" ".join((c or "").split()) for c in r] for r in table.extract()]
        if len(rows) < 2:
            continue
        head, start = rows[0], 1
        if not rows[1][0]:  # two header rows, such as Q2FY26 over Revenue
            for i in range(1, len(head)):
                head[i] = head[i] or head[i - 1]
            head, start = [f"{a} {b}".strip() for a, b in zip(head, rows[1])], 2
        for row in rows[start:]:
            cells = [f"{h} = {v}" for h, v in zip(head[1:], row[1:]) if v]
            if cells:
                lines.append(f"Table row {row[0]}: " + "; ".join(cells) + ".")
    return "\n".join(lines)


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
                text = table_text(page) + "\n" + page_text(page)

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