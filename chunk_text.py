
from pathlib import Path
import re

# 1. Folder containing all cleaned textbook files
input_dir = Path(
    r"C:\RAG _PROJECT\BookBuddy\data\extracted"
)

# 2. File where all chunks will be saved
output_path = input_dir / "all_chunks.txt"

# 3. Chunk settings
chunk_size = 500
overlap = 50

all_chunks = []
chunk_number = 0

# 4. Find every cleaned chapter file
text_files = sorted(input_dir.glob("*_cleaned.txt"))

# 5. Process each chapter
for file_path in text_files:
    text = file_path.read_text(encoding="utf-8")

    # Separate text using page markers
    pages = re.split(r"--- PAGE (\d+) ---", text)

    # Page text appears after each page number
    for i in range(1, len(pages), 2):
        page_number = pages[i]
        page_text = pages[i + 1].strip()

        # Skip empty pages
        if not page_text:
            continue

        # Split this page into chunks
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

            # Move forward, keeping overlap
            start += chunk_size - overlap

# 6. Save all chunks
output_path.write_text(
    "\n".join(all_chunks),
    encoding="utf-8"
)

# 7. Show results
print("Chunking completed!")
print("Text files processed:", len(text_files))
print("Total chunks created:", chunk_number)
print("Chunk size:", chunk_size)
print("Overlap:", overlap)
print("Saved to:", output_path)
