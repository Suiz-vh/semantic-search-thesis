import json
import numpy as np

# Load embeddings
embeddings = np.load(
    "embeddings/quora_sample_1000.npy"
)

# Load metadata
metadata = []

with open(
    "embeddings/quora_sample_1000_metadata.jsonl",
    "r",
    encoding="utf-8"
) as file:
    for line in file:
        metadata.append(json.loads(line))

# Verification
print("===== EMBEDDING VERIFICATION =====")

print("Embedding shape:", embeddings.shape)
print("Metadata count:", len(metadata))

print("\n===== FIRST DOCUMENT =====")

print("Document ID:", metadata[0]["id"])
print("Document text:", metadata[0]["text"])

print("\n===== FIRST EMBEDDING =====")

print(embeddings[0][:10])

# Check consistency
assert embeddings.shape[0] == len(metadata)
assert embeddings.shape[1] == 384
assert np.isfinite(embeddings).all()

print("\nAll verification checks passed!")