"""Masukkan korpus primer + embedding ke PostgreSQL (tabel baru primary_documents)."""
import json
import random

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

DB_CONFIG = {
    "host": "localhost",
    "port": 5434,
    "dbname": "semantic_search",
    "user": "semantic_user",
    "password": "semantic_pass",
}

CORPUS = "dataset/processed/corpus.jsonl"
EMB_PATH = "embeddings/primary_corpus_embeddings.npy"
IDS_PATH = "embeddings/primary_corpus_ids.json"
DIM = 384


def main():
    rows = {}
    with open(CORPUS, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[r["id"]] = r
    ids = json.load(open(IDS_PATH, encoding="utf-8"))
    emb = np.load(EMB_PATH)
    assert len(ids) == len(emb) == len(rows), "jumlah id, embedding, dan korpus tidak sama"
    assert set(ids) == set(rows), "id embedding tidak cocok dengan korpus"
    assert emb.shape[1] == DIM

    data = []
    for i, doc_id in enumerate(ids):
        r = rows[doc_id]
        data.append((doc_id, r["domain"], r["source"], r["title"], r["url"],
                     r["license"], r["text"], emb[i]))

    print("Connecting to PostgreSQL...")
    with psycopg.connect(**DB_CONFIG) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS primary_documents (
                id        TEXT PRIMARY KEY,
                domain    TEXT NOT NULL,
                source    TEXT NOT NULL,
                title     TEXT,
                url       TEXT,
                license   TEXT,
                content   TEXT NOT NULL,
                embedding vector({DIM}) NOT NULL
            )
        """)
        conn.execute("TRUNCATE primary_documents")
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO primary_documents
                   (id, domain, source, title, url, license, content, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                data,
            )

        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM primary_documents")
            print("Total documents:", cur.fetchone()[0])
            cur.execute("SELECT domain, count(*) FROM primary_documents GROUP BY domain ORDER BY domain")
            for domain, n in cur.fetchall():
                print(f"  {domain:<14}{n}")

            print("\nUji self-retrieval (peringkat 1 harus passage itu sendiri, similarity ~1.0):")
            random.seed(1)
            ok = 0
            samples = random.sample(range(len(ids)), 5)
            for i in samples:
                cur.execute(
                    """SELECT id, 1 - (embedding <=> %s) AS sim
                       FROM primary_documents ORDER BY embedding <=> %s LIMIT 1""",
                    (emb[i], emb[i]),
                )
                top_id, sim = cur.fetchone()
                good = top_id == ids[i]
                ok += good
                print(f"  {ids[i]} -> {top_id}  sim={sim:.4f}  {'OK' if good else 'GAGAL'}")
            print(f"{ok}/{len(samples)} lolos")


if __name__ == "__main__":
    main()
