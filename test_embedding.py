
import ollama

text = """
Plants need sunlight to prepare their food.
"""
response = ollama.embeddings(
    model="nomic-embed-text",
    prompt=text
)

embedding = response["embedding"]

print("Original text:", text)
print("Number of values in embedding:", len(embedding))
print("First 10 values:", embedding[:10])
