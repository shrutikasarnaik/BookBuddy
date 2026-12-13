
from pathlib import Path
import fitz
import unicodedata

# Folder containing all textbook PDFs
input_dir = Path(
    r"C:\RAG _PROJECT\BookBuddy\data\raw\gecu1dd"
)

# Folder where extracted text will be saved
output_dir = Path(
    r"C:\RAG _PROJECT\BookBuddy\data\extracted"
)
output_dir.mkdir(parents=True, exist_ok=True)

# Find all PDF files
pdf_files = sorted(input_dir.glob("*.pdf"))

if not pdf_files:
    print("No PDF files found!")
    raise SystemExit

total_pages = 0

# Process each PDF
for pdf_path in pdf_files:
    doc = fitz.open(pdf_path)
    all_pages = []

    for page_number, page in enumerate(doc, start=1):
        text = page.get_text()

        # Clean Unicode characters
        text = unicodedata.normalize("NFKC", text)

        # Preserve page boundaries
        all_pages.append(
            f"\n--- PAGE {page_number} ---\n{text}"
        )

    doc.close()

    # Combine all pages of this chapter
    full_text = "\n".join(all_pages)

    # Save one text file per PDF
    output_path = output_dir / f"{pdf_path.stem}_cleaned.txt"
    output_path.write_text(full_text, encoding="utf-8")

    total_pages += len(all_pages)

    print(
        f"Processed: {pdf_path.name} | "
        f"Pages: {len(all_pages)} | "
        f"Saved: {output_path.name}"
    )

print("\nExtraction completed!")
print("Total PDFs processed:", len(pdf_files))
print("Total pages processed:", total_pages)
