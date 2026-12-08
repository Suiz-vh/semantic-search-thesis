import os
import json
import numpy as np
import psycopg
from pgvector.psycopg import register_vector

DB_CONFIG = {
    "host": "localhost",
    "port": 5434,
    "dbname": "semantic_search",
    "user": "semantic_user",
    "password": os.environ["PGPASSWORD"]
}

EMBEDDING_PATH = "embeddings/quora_sample_1000.npy"
METADATA_PATH = "embeddings/quora_sample_1000_metadata.jsonl"


def main():
    print("Loading embeddings and metadata...")

    embeddings = np.load(EMBEDDING_PATH)

    metadata = []
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        for line in file:
            metadata.append(json.loads(line))

    print(f"Embeddings loaded: {len(embeddings)}")
    print(f"Metadata loaded: {len(metadata)}")

    if len(embeddings) != len(metadata):
        raise ValueError("Embedding and metadata counts do not match!")

    print("\nConnecting to PostgreSQL...")

    with psycopg.connect(**DB_CONFIG) as conn:
        register_vector(conn)

        with conn.cursor() as cur:
            data = [
                (
                    item["id"],
                    item["text"],
                    embedding
                )
                for item, embedding in zip(metadata, embeddings)
            ]

            cur.executemany(
                """
                INSERT INTO quora_documents (id, content, embedding)
                VALUES (%s, %s, %s)
                ON CONFLICT (id) DO NOTHING;
                """,
                data
            )

            cur.execute("SELECT COUNT(*) FROM quora_documents;")
            total = cur.fetchone()[0]

        print("\nInsertion completed!")
        print(f"Total documents in database: {total}")


if __name__ == "__main__":
    main()
