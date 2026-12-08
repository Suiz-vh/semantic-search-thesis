"""ANN recall@10: berapa dari top-10 Exact yang juga ada di top-10 ANN. Contoh:
   python src/ann_recall.py ivfflat_probes5 hnsw_ef_search40"""
import json
import sys

def load(name):
    return {r["qid"]: r["results"] for r in map(json.loads, open(f"results/runs/{name}.jsonl", encoding="utf-8"))}

exact = load("exact")
for name in sys.argv[1:]:
    run = load(name)
    scores = [len(set(exact[q]) & set(run[q])) / len(exact[q]) for q in exact]
    print(f"{name}: ANN recall@10 = {sum(scores)/len(scores):.3f} (terendah {min(scores):.1f}, query dengan recall < 1.0: {sum(s < 1 for s in scores)})")
