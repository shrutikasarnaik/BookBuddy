   
from pathlib import Path
import json
import ollama
import numpy as np

# Load saved textbook chunks and embeddings
data_path = Path(
    r"C:\RAG _PROJECT\BookBuddy\data\extracted\embeddings.json"
)

chunks = json.loads(data_path.read_text(encoding="utf-8"))

# Ask a question
question = input("Ask a textbook question: ")

# Convert the question into an embedding
response = ollama.embeddings(
    model="nomic-embed-text",
    prompt=question
)
question_vector = np.array(response["embedding"])

# Compare question with every textbook chunk
for chunk in chunks:
    chunk_vector = np.array(chunk["embedding"])

    similarity = np.dot(question_vector, chunk_vector) / (
        np.linalg.norm(question_vector)
        * np.linalg.norm(chunk_vector)
    )

    chunk["similarity"] = float(similarity)

# Sort from most similar to least similar
results = sorted(
    chunks,
    key=lambda chunk: chunk["similarity"],
    reverse=True
)

# Display the top 3 matching passages
print("\nMost relevant textbook passages:\n")

for result in results[:3]:
    print("-" * 50)
    print("Source:", result["source"])
    print("Page:", result["page"])
    print("Similarity:", round(result["similarity"], 4))
    print("Text:", result["text"][:500])
    print()
