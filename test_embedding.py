
import ollama

# Take one sample textbook passage
text = """
Plants need sunlight to prepare their food.
"""

# Convert the passage into an embedding vector
response = ollama.embeddings(
    model="nomic-embed-text",
    prompt=text
)

embedding = response["embedding"]

print("Original text:", text)
print("Number of values in embedding:", len(embedding))
print("First 10 values:", embedding[:10])
