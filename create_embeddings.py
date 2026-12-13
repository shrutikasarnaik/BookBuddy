
from pathlib import Path
import json
import re
import ollama

# Input file containing all textbook chunks
input_path = Path(
    r"C:\RAG _PROJECT\BookBuddy\data\extracted\all_chunks.txt"
)

# Output file for embeddings and metadata
output_path = Path(
    r"C:\RAG _PROJECT\BookBuddy\data\extracted\embeddings.json"
)

text = input_path.read_text(encoding="utf-8")

# Split the file into individual chunks
blocks = re.split(r"--- CHUNK \d+ ---\n", text)
chunks = []

for block in blocks:
    if not block.strip():
        continue

    source_match = re.search(r"Source: (.+)", block)
    page_match = re.search(r"Page: (\d+)", block)
    content_match = re.search(r"Text:\n(.*)", block, re.DOTALL)

    if not (source_match and page_match and content_match):
        continue

    chunks.append({
        "source": source_match.group(1).strip(),
        "page": int(page_match.group(1)),
        "text": content_match.group(1).strip()
    })

print("Chunks found:", len(chunks))

# Generate one vector for each chunk
for index, chunk in enumerate(chunks, start=1):
    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=chunk["text"]
    )

    chunk["embedding"] = response["embedding"]

    if index % 50 == 0:
        print(f"Embedded {index}/{len(chunks)} chunks")

# Save everything locally
output_path.write_text(
    json.dumps(chunks, ensure_ascii=False),
    encoding="utf-8"
)

print("\nEmbedding generation completed!")
print("Total embeddings:", len(chunks))
print("Saved to:", output_path)
