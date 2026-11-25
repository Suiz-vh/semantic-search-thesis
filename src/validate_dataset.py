import json
import csv
from pathlib import Path
from collections import Counter

DATASET_DIR = Path("datasets/quora")

CORPUS_PATH = DATASET_DIR / "corpus.jsonl"
QUERIES_PATH = DATASET_DIR / "queries.jsonl"

QRELS_FILES = {
    "dev": DATASET_DIR / "qrels/dev.tsv",
    "test": DATASET_DIR / "qrels/test.tsv"
}


def validate_jsonl(file_path, id_field="_id", text_field="text"):
    ids = set()
    duplicate_ids = []
    missing_ids = 0
    missing_text = 0
    invalid_json = 0

    with open(file_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)

                record_id = record.get(id_field)
                text = record.get(text_field)

                if not record_id:
                    missing_ids += 1
                    continue

                if record_id in ids:
                    duplicate_ids.append(record_id)
                else:
                    ids.add(record_id)

                if not isinstance(text, str) or not text.strip():
                    missing_text += 1

            except json.JSONDecodeError:
                invalid_json += 1

    return {
        "ids": ids,
        "duplicate_ids": duplicate_ids,
        "missing_ids": missing_ids,
        "missing_text": missing_text,
        "invalid_json": invalid_json
    }


def validate_qrels(file_path, query_ids, corpus_ids):
    qrels_query_ids = set()
    qrels_corpus_ids = set()
    pairs = set()

    duplicate_pairs = 0
    missing_queries = set()
    missing_documents = set()
    invalid_scores = 0

    score_distribution = Counter()

    with open(file_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")

        for row in reader:
            query_id = row["query-id"]
            corpus_id = row["corpus-id"]

            try:
                score = int(row["score"])
            except (ValueError, TypeError):
                invalid_scores += 1
                continue

            qrels_query_ids.add(query_id)
            qrels_corpus_ids.add(corpus_id)

            score_distribution[score] += 1

            if query_id not in query_ids:
                missing_queries.add(query_id)

            if corpus_id not in corpus_ids:
                missing_documents.add(corpus_id)

            pair = (query_id, corpus_id)

            if pair in pairs:
                duplicate_pairs += 1
            else:
                pairs.add(pair)

    return {
        "unique_queries": len(qrels_query_ids),
        "unique_documents": len(qrels_corpus_ids),
        "duplicate_pairs": duplicate_pairs,
        "missing_queries": missing_queries,
        "missing_documents": missing_documents,
        "invalid_scores": invalid_scores,
        "score_distribution": score_distribution
    }


def main():
    print("===== JSONL VALIDATION =====")

    corpus = validate_jsonl(CORPUS_PATH)
    queries = validate_jsonl(QUERIES_PATH)

    print("\nCORPUS")
    print("Unique IDs:", len(corpus["ids"]))
    print("Duplicate IDs:", len(corpus["duplicate_ids"]))
    print("Missing IDs:", corpus["missing_ids"])
    print("Missing text:", corpus["missing_text"])
    print("Invalid JSON:", corpus["invalid_json"])

    print("\nQUERIES")
    print("Unique IDs:", len(queries["ids"]))
    print("Duplicate IDs:", len(queries["duplicate_ids"]))
    print("Missing IDs:", queries["missing_ids"])
    print("Missing text:", queries["missing_text"])
    print("Invalid JSON:", queries["invalid_json"])

    print("\n===== QRELS VALIDATION =====")

    for name, path in QRELS_FILES.items():
        result = validate_qrels(
            path,
            queries["ids"],
            corpus["ids"]
        )

        print(f"\n{name.upper()} QRELS")
        print("Unique queries:", result["unique_queries"])
        print("Unique documents:", result["unique_documents"])
        print("Duplicate query-document pairs:",
              result["duplicate_pairs"])

        print("Missing query references:",
              len(result["missing_queries"]))

        print("Missing document references:",
              len(result["missing_documents"]))

        print("Invalid scores:", result["invalid_scores"])
        print("Score distribution:",
              dict(result["score_distribution"]))


if __name__ == "__main__":
    main()