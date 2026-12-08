"""Jalankan 100 query pada satu konfigurasi dan simpan top-K + latency. Contoh:
   python src/run_search.py exact
   python src/run_search.py ivfflat probes=5
   python src/run_search.py hnsw ef_search=40
Index yang sesuai harus sedang aktif (lihat build_index.py). Password dari PGPASSWORD."""
import json
import os
import sys
import time

import numpy as np

try:
    import psycopg
except ImportError:
    import psycopg2 as psycopg

K, REPEATS = 10, 5
method = sys.argv[1]
params = {k: int(v) for k, v in (a.split("=") for a in sys.argv[2:])}
queries = [json.loads(l) for l in open("dataset/queries/queries.jsonl", encoding="utf-8")]

cache = "embeddings/query_embeddings.npy"
if os.path.exists(cache) and np.load(cache).shape[0] == len(queries):
    qemb = np.load(cache)
else:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    qemb = model.encode([q["text"] for q in queries], normalize_embeddings=True)
    np.save(cache, qemb)

conn = psycopg.connect(host="localhost", port=5434, dbname="semantic_search",
                       user="semantic_user", password=os.environ["PGPASSWORD"])
conn.autocommit = True
cur = conn.cursor()

if method != "exact":
    need = {"hnsw": "idx_embedding_hnsw", "ivfflat": "idx_embedding_ivfflat"}[method]
    cur.execute("SELECT 1 FROM pg_indexes WHERE indexname = %s", (need,))
    if cur.fetchone() is None:
        sys.exit(f"Index {need} tidak aktif. Bangun dulu dengan build_index.py.")

if method == "exact":
    cur.execute("SET enable_indexscan = off")
    cur.execute("SET enable_bitmapscan = off")
else:
    cur.execute("SET enable_seqscan = off")
    if method == "hnsw":
        cur.execute(f"SET hnsw.ef_search = {params['ef_search']}")
    else:
        cur.execute(f"SET ivfflat.probes = {params['probes']}")

SQL = ("SELECT id, 1 - (embedding <=> %s::vector) FROM primary_documents "
       "ORDER BY embedding <=> %s::vector LIMIT %s")


def vec_text(v):
    return "[" + ",".join(f"{x:.7f}" for x in v) + "]"


def run(v):
    s = vec_text(v)
    t0 = time.perf_counter()
    cur.execute(SQL, (s, s, K))
    rows = cur.fetchall()
    return rows, (time.perf_counter() - t0) * 1000


cur.execute("EXPLAIN " + SQL, (vec_text(qemb[0]), vec_text(qemb[0]), K))
plan = [r[0] for r in cur.fetchall()]
print("rencana:", [l.strip() for l in plan if "Scan" in l][:1])

for v in qemb:                       # pemanasan, tidak dicatat
    run(v)

lat = [[] for _ in queries]
last = [None] * len(queries)
for _ in range(REPEATS):
    for i, v in enumerate(qemb):
        rows, ms = run(v)
        lat[i].append(round(ms, 3))
        last[i] = rows

name = method + "".join(f"_{k}{v}" for k, v in params.items())
path = f"results/runs/{name}.jsonl"
with open(path, "w", encoding="utf-8") as f:
    for q, rows, l in zip(queries, last, lat):
        f.write(json.dumps({"qid": q["id"], "domain": q["domain"], "type": q["type"],
                            "results": [r[0] for r in rows],
                            "scores": [round(float(r[1]), 5) for r in rows],
                            "latency_ms": l}) + "\n")
allv = np.array([x for l in lat for x in l])
print(f"{name}: rata-rata {allv.mean():.2f} ms, p95 {np.percentile(allv, 95):.2f} ms -> {path}")
