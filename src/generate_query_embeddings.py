
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# Configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
QUERY_PATH = "datasets/quora/queries.jsonl"
OUTPUT_PATH = "embeddings/quora_sample_queries.npy"
METADATA_PATH = "embeddings/quora_sample_queries_metadata.jsonl"

SAMPLE_SIZE = 100

# Load model
print("Loading embedding model...")
model = SentenceTransformer(MODEL_NAME)

# Load sample queries
queries = []

with open(QUERY_PATH, "r", encoding="utf-8") as file:
    for line in file:
        if len(queries) >= SAMPLE_SIZE:
            break

        queries.append(json.loads(line))

query_ids = [query["_id"] for query in queries]
query_texts = [query["text"] for query in queries]

# Generate embeddings
print("Generating query embeddings...")

query_embeddings = model.encode(
    query_texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Save embeddings
np.save(OUTPUT_PATH, query_embeddings)

# Save metadata
with open(METADATA_PATH, "w", encoding="utf-8") as file:
    for query_id, query_text in zip(query_ids, query_texts):
        file.write(json.dumps({
            "id": query_id,
            "text": query_text
        }) + "\n")

print("\nQuery embedding generation completed!")
print("Embedding shape:", query_embeddings.shape)
print("Number of queries:", len(query_texts))
