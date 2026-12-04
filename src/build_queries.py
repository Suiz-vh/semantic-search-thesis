"""Bangun dataset/queries/queries.jsonl dari draft_<domain>.txt."""
import json
import os
import sys
from collections import Counter
from pathlib import Path

DOMAINS = [("python", "py"), ("database", "db"), ("webdev", "web"), ("software_eng", "se")]
TYPES = {"N": "natural", "K": "keyword", "P": "paraphrase"}
PER_DOMAIN = 25
EXPECT = {"natural": 10, "keyword": 8, "paraphrase": 7}
DIR = Path("dataset/queries")
OUT = DIR / "queries.jsonl"


def main():
    if OUT.exists() and not os.access(OUT, os.W_OK):
        sys.exit(f"{OUT} sudah dikunci (beku). Berhenti supaya tidak menimpa.")
    problems, records, seen = [], [], {}
    for dom, key in DOMAINS:
        path = DIR / f"draft_{dom}.txt"
        if not path.exists():
            problems.append(f"{path} tidak ada")
            continue
        counts, n = Counter(), 0
        for ln, line in enumerate(open(path, encoding="utf-8"), 1):
            line = line.strip()
            if not line:
                continue
            if len(line) < 3 or line[1] != ":" or line[0] not in TYPES:
                problems.append(f"{path}:{ln} format salah (harus N:, K:, atau P:)")
                continue
            typ, text = TYPES[line[0]], line[2:].strip()
            words = len(text.split())
            if not 2 <= words <= 25:
                problems.append(f"{path}:{ln} panjang {words} kata (harus 2-25)")
            low = text.lower()
            if low in seen:
                problems.append(f"{path}:{ln} duplikat dengan {seen[low]}")
            else:
                seen[low] = f"{path.name}:{ln}"
            counts[typ] += 1
            n += 1
            records.append({"id": f"q_{key}_{n:02d}", "domain": dom, "type": typ, "text": text})
        if n != PER_DOMAIN or dict(counts) != EXPECT:
            problems.append(f"{dom}: jumlah {n}, pembagian {dict(counts)} (harus {PER_DOMAIN}, {EXPECT})")
    if problems:
        print("MASALAH:")
        for p in problems:
            print(" -", p)
        sys.exit(1)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"OK: {len(records)} query ditulis ke {OUT}")
    for dom, _ in DOMAINS:
        c = Counter(r["type"] for r in records if r["domain"] == dom)
        print(f"  {dom:13} {dict(c)}")


main()
