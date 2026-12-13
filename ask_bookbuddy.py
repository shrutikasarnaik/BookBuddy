
from pathlib import Path
import json
import numpy as np
import ollama

# Load textbook chunks and embeddings
data_path = Path("data/extracted/embeddings.json")
chunks = json.loads(data_path.read_text(encoding="utf-8"))

# Get the student's question
question = input("Ask BookBuddy: ")

# Convert the question into an embedding
response = ollama.embeddings(
    model="nomic-embed-text",
    prompt=question
)
question_vector = np.array(response["embedding"])

# Find the three most relevant chunks
for chunk in chunks:
    vector = np.array(chunk["embedding"])

    similarity = np.dot(question_vector, vector) / (
        np.linalg.norm(question_vector) * np.linalg.norm(vector)
    )
    chunk["similarity"] = float(similarity)

results = sorted(
    chunks,
    key=lambda item: item["similarity"],
    reverse=True
)[:3]

# Build context from textbook passages
context = "\n\n".join(
    f"Source: {item['source']}, Page: {item['page']}\n{item['text']}"
    for item in results
)

# Generate an answer using the local Qwen model
prompt = f"""
You are BookBuddy, an assistant for school students.
Answer in simple language using only the textbook context.
If the context does not contain the answer, say so.
Do not invent facts.

Textbook context:
{context}

Student question: {question}

Answer:
"""

answer = ollama.generate(
    model="qwen2.5:3b",
    prompt=prompt
)

print("\nBookBuddy's answer:\n")
print(answer["response"])

print("\nTextbook sources:")
for item in results:
    print(f"- {item['source']}, page {item['page']}")
