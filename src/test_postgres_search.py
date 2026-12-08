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

QUERY_EMBEDDING_PATH = "embeddings/quora_sample_queries.npy"
QUERY_METADATA_PATH = "embeddings/quora_sample_queries_metadata.jsonl"

TOP_K = 5


def main():
    print("Loading query embeddings and metadata...")

    query_embeddings = np.load(QUERY_EMBEDDING_PATH)

    query_metadata = []
    with open(QUERY_METADATA_PATH, "r", encoding="utf-8") as file:
        for line in file:
            query_metadata.append(json.loads(line))

    print(f"Queries loaded: {len(query_embeddings)}")

    print("\nConnecting to PostgreSQL...")

    with psycopg.connect(**DB_CONFIG) as conn:
        register_vector(conn)

        with conn.cursor() as cur:
            for i in range(min(5, len(query_embeddings))):
                query_id = query_metadata[i]["id"]
                query_text = query_metadata[i]["text"]
                query_embedding = query_embeddings[i]

                print("\n" + "=" * 70)
                print(f"Query ID: {query_id}")
                print(f"Query: {query_text}")
                print("=" * 70)

                cur.execute(
                    """
                    SELECT
                        id,
                        content,
                        1 - (embedding <=> %s) AS similarity
                    FROM quora_documents
                    ORDER BY embedding <=> %s
                    LIMIT %s;
                    """,
                    (query_embedding, query_embedding, TOP_K)
                )

                results = cur.fetchall()

                for rank, result in enumerate(results, start=1):
                    doc_id, content, similarity = result

                    print(f"\nRank {rank}")
                    print(f"Document ID: {doc_id}")
                    print(f"Similarity: {similarity:.4f}")
                    print(f"Content: {content}")


if __name__ == "__main__":
    main()
