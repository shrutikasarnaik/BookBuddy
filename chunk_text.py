
from pathlib import Path
import re


input_dir = Path(
    r"C:\RAG _PROJECT\BookBuddy\data\extracted"
)

output_path = input_dir / "all_chunks.txt"

chunk_size = 500
overlap = 50

all_chunks = []
chunk_number = 0

text_files = sorted(input_dir.glob("*_cleaned.txt"))

for file_path in text_files:
    text = file_path.read_text(encoding="utf-8")

    pages = re.split(r"--- PAGE (\d+) ---", text)

    for i in range(1, len(pages), 2):
        page_number = pages[i]
        page_text = pages[i + 1].strip()

        if not page_text:
            continue

        start = 0

        while start < len(page_text):
            end = start + chunk_size
            chunk_text = page_text[start:end].strip()

            if chunk_text:
                chunk_number += 1

                all_chunks.append(
                    f"--- CHUNK {chunk_number} ---\n"
                    f"Source: {file_path.name}\n"
                    f"Page: {page_number}\n"
                    f"Text:\n{chunk_text}\n"
                )
            start += chunk_size - overlap

output_path.write_text(
    "\n".join(all_chunks),
    encoding="utf-8"
)

print("Chunking completed!")
print("Text files processed:", len(text_files))
print("Total chunks created:", chunk_number)
print("Chunk size:", chunk_size)
print("Overlap:", overlap)
print("Saved to:", output_path)
