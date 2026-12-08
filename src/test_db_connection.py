import os

import psycopg
from pgvector.psycopg import register_vector

# Database configuration
DB_CONFIG = {
    "host": "localhost",
    "port": 5434,
    "dbname": "semantic_search",
    "user": "semantic_user",
    "password": os.environ["PGPASSWORD"]
}

try:
    # Connect to PostgreSQL
    with psycopg.connect(**DB_CONFIG) as conn:

        # Register pgvector support
        register_vector(conn)

        with conn.cursor() as cur:
            cur.execute("SELECT version();")
            postgres_version = cur.fetchone()[0]

            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
            pgvector_version = cur.fetchone()[0]

        print("Database connection successful!")
        print("PostgreSQL:", postgres_version.split(",")[0])
        print("pgvector extension:", pgvector_version)

except Exception as e:
    print("Database connection failed!")
    print(e)
