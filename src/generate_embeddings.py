import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# =====================================
# CONFIGURATION
# =====================================

DATASET_PATH = Path("datasets/quora/corpus.jsonl")

OUTPUT_DIR = Path("embeddings")

EMBEDDING_PATH = OUTPUT_DIR / "quora_sample_1000.npy"

METADATA_PATH = OUTPUT_DIR / "quora_sample_1000_metadata.jsonl"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SAMPLE_SIZE = 1000

BATCH_SIZE = 32


# =====================================
# LOAD DATASET
# =====================================

def load_corpus(file_path, limit):
    documents = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            documents.append({
                "id": record["_id"],
                "text": record["text"]
            })

            if len(documents) >= limit:
                break

    return documents


# =====================================
# GENERATE EMBEDDINGS
# =====================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading corpus...")

    documents = load_corpus(DATASET_PATH, SAMPLE_SIZE)

    texts = [doc["text"] for doc in documents]

    print(f"Loaded documents: {len(documents)}")

    print("\nLoading Transformer model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Model loaded successfully.")

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # =================================
    # SAVE EMBEDDINGS
    # =================================

    np.save(EMBEDDING_PATH, embeddings)

    # =================================
    # SAVE METADATA
    # =================================

    with open(METADATA_PATH, "w", encoding="utf-8") as file:

        for document in documents:
            file.write(json.dumps(document) + "\n")

    # =================================
    # DISPLAY RESULTS
    # =================================

    print("\n===== EMBEDDING RESULTS =====")

    print("Number of documents:", len(documents))

    print("Embedding shape:", embeddings.shape)

    print("Embedding dimension:", embeddings.shape[1])

    print("Embedding file:", EMBEDDING_PATH)

    print("Metadata file:", METADATA_PATH)

    print("\nEmbedding generation completed!")


if __name__ == "__main__":
    main()