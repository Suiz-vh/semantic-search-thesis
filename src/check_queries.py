import json
import numpy as np
from sentence_transformers import SentenceTransformer

PREFIX = {"python": ("py_",), "database": ("pg_",), "webdev": ("mdn_",), "software_eng": ("pgit_", "ghd_")}
emb = np.load("embeddings/primary_corpus_embeddings.npy")
ids = json.load(open("embeddings/primary_corpus_ids.json"))
title = {}
for line in open("dataset/processed/corpus.jsonl", encoding="utf-8"):
    r = json.loads(line); title[r["id"]] = r["title"]
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
for dom, pre in PREFIX.items():
    print("=" * 20, dom)
    for line in open(f"dataset/queries/draft_{dom}.txt", encoding="utf-8"):
        if ": " not in line:
            continue
        tag, q = line.rstrip("\n").split(": ", 1)
        v = model.encode([q], normalize_embeddings=True)[0]
        s = emb @ v
        top = np.argsort(-s)[:3]
        flag = ""
        if not ids[top[0]].startswith(pre): flag += " [SUMBER BEDA]"
        if s[top[0]] < 0.40: flag += " [SKOR RENDAH]"
        print(f"{tag} {q}{flag}")
        for i in top:
            print(f"     {s[i]:.2f}  {ids[i]}  {title[ids[i]][:60]}")
