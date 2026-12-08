"""Bangun satu index vector, ukur waktunya. Contoh:
   python src/build_index.py hnsw m=16 ef_construction=64
   python src/build_index.py ivfflat lists=50
Password dibaca dari variabel lingkungan PGPASSWORD."""
import json
import os
import sys
import time

try:
    import psycopg
except ImportError:
    import psycopg2 as psycopg

method = sys.argv[1]
params = {k: int(v) for k, v in (a.split("=") for a in sys.argv[2:])}
conn = psycopg.connect(host="localhost", port=5434, dbname="semantic_search",
                       user="semantic_user", password=os.environ["PGPASSWORD"])
conn.autocommit = True
cur = conn.cursor()

cur.execute("""SELECT indexname FROM pg_indexes WHERE tablename = 'primary_documents'
               AND (indexdef ILIKE '%using hnsw%' OR indexdef ILIKE '%using ivfflat%')""")
for (name,) in cur.fetchall():
    cur.execute(f"DROP INDEX {name}")
    print("index lama dihapus:", name)

if method == "hnsw":
    name = "idx_embedding_hnsw"
    sql = (f"CREATE INDEX {name} ON primary_documents USING hnsw (embedding vector_cosine_ops) "
           f"WITH (m = {params['m']}, ef_construction = {params['ef_construction']})")
elif method == "ivfflat":
    name = "idx_embedding_ivfflat"
    sql = (f"CREATE INDEX {name} ON primary_documents USING ivfflat (embedding vector_cosine_ops) "
           f"WITH (lists = {params['lists']})")
else:
    sys.exit("metode harus hnsw atau ivfflat")

t0 = time.perf_counter()
cur.execute(sql)
build_s = time.perf_counter() - t0
cur.execute("ANALYZE primary_documents")
cur.execute(f"SELECT pg_relation_size('{name}')")
size_bytes = cur.fetchone()[0]
cur.execute("SHOW maintenance_work_mem")
mwm = cur.fetchone()[0]

print(f"{method} {params}: dibangun dalam {build_s:.3f} detik, ukuran {size_bytes/1024:.0f} KB, maintenance_work_mem={mwm}")
os.makedirs("results", exist_ok=True)
with open("results/index_build_log.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps({"method": method, "params": params, "build_seconds": round(build_s, 4),
                        "size_bytes": size_bytes, "maintenance_work_mem": mwm}) + "\n")

# Cek apakah planner bisa memakai index ini (seqscan dimatikan hanya untuk cek)
cur.execute("SET enable_seqscan = off")
cur.execute("""EXPLAIN SELECT id FROM primary_documents
               ORDER BY embedding <=> (SELECT embedding FROM primary_documents WHERE id = 'py_00001')
               LIMIT 10""")
plan = "\n".join(r[0] for r in cur.fetchall())
print(plan)
print("INDEX DIPAKAI" if name in plan else "INDEX TIDAK DIPAKAI")
