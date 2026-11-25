"""Embed korpus primer dengan model yang sama seperti prototipe."""
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384
CORPUS = Path("dataset/processed/corpus.jsonl")
OUT_DIR = Path("embeddings")
EMB_OUT = OUT_DIR / "primary_corpus_embeddings.npy"
IDS_OUT = OUT_DIR / "primary_corpus_ids.json"


def main():
    OUT_DIR.mkdir(exist_ok=True)
    rows = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
    ids = [r["id"] for r in rows]
    texts = [r["text"] for r in rows]
    assert len(set(ids)) == len(ids), "ID tidak unik"
    print(f"Passages: {len(texts)}")

    model = SentenceTransformer(MODEL_NAME)
    print("max_seq_length:", model.max_seq_length)

    emb = model.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype("float32")

    norms = np.linalg.norm(emb, axis=1)
    print("shape:", emb.shape, "| norma min/max:", round(float(norms.min()), 4), round(float(norms.max()), 4))
    assert emb.shape == (len(texts), DIM), "dimensi tidak sesuai"
    assert np.allclose(norms, 1.0, atol=1e-3), "embedding tidak ternormalisasi"
    assert not np.isnan(emb).any(), "ada NaN"

    np.save(EMB_OUT, emb)
    with open(IDS_OUT, "w", encoding="utf-8") as f:
        json.dump(ids, f)
    print(f"Tersimpan: {EMB_OUT} dan {IDS_OUT}")


if __name__ == "__main__":
    main()
