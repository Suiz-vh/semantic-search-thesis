
import json
import numpy as np

# Load document embeddings
document_embeddings = np.load(
    "embeddings/quora_sample_1000.npy"
)

# Load query embeddings
query_embeddings = np.load(
    "embeddings/quora_sample_queries.npy"
)

# Load document metadata
documents = []

with open(
    "embeddings/quora_sample_1000_metadata.jsonl",
    "r",
    encoding="utf-8"
) as file:
    for line in file:
        documents.append(json.loads(line))

# Load query metadata
queries = []

with open(
    "embeddings/quora_sample_queries_metadata.jsonl",
    "r",
    encoding="utf-8"
) as file:
    for line in file:
        queries.append(json.loads(line))

# Select the first query
query_index = 0
query_vector = query_embeddings[query_index]

# Calculate cosine similarity
similarity_scores = np.dot(
    document_embeddings,
    query_vector
)

# Get Top-5 most similar documents
top_k = 5

top_indices = np.argsort(similarity_scores)[::-1][:top_k]

# Display results
print("===== SEMANTIC SEARCH =====")
print("Query:", queries[query_index]["text"])

print("\n===== TOP 5 RESULTS =====")

for rank, index in enumerate(top_indices, start=1):
    print(f"\nRank: {rank}")
    print("Document ID:", documents[index]["id"])
    print("Similarity Score:", similarity_scores[index])
    print("Document:", documents[index]["text"])
