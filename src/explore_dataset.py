import json
import csv
from pathlib import Path

# Dataset directory
DATASET_DIR = Path("datasets/quora")

CORPUS_PATH = DATASET_DIR / "corpus.jsonl"
QUERIES_PATH = DATASET_DIR / "queries.jsonl"

DEV_QRELS_PATH = DATASET_DIR / "qrels/dev.tsv"
TEST_QRELS_PATH = DATASET_DIR / "qrels/test.tsv"


def count_jsonl(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return sum(1 for _ in file)


def count_tsv(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return sum(1 for _ in file) - 1


def read_first_json(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.loads(next(file))


def inspect_qrels(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")

        print(f"\nFile: {file_path}")
        print("Columns:", reader.fieldnames)

        for row in list(reader)[:3]:
            print(row)


def main():
    print("===== QUORA BEIR DATASET EXPLORATION =====")

    # Count records
    corpus_count = count_jsonl(CORPUS_PATH)
    queries_count = count_jsonl(QUERIES_PATH)

    dev_count = count_tsv(DEV_QRELS_PATH)
    test_count = count_tsv(TEST_QRELS_PATH)

    print("\n===== DATASET STATISTICS =====")
    print(f"Corpus documents : {corpus_count:,}")
    print(f"Queries          : {queries_count:,}")
    print(f"Dev qrels        : {dev_count:,}")
    print(f"Test qrels       : {test_count:,}")

    # Inspect corpus sample
    print("\n===== CORPUS SAMPLE =====")
    print(read_first_json(CORPUS_PATH))

    # Inspect query sample
    print("\n===== QUERY SAMPLE =====")
    print(read_first_json(QUERIES_PATH))

    # Inspect qrels
    print("\n===== QRELS SAMPLE =====")
    inspect_qrels(DEV_QRELS_PATH)
    inspect_qrels(TEST_QRELS_PATH)


if __name__ == "__main__":
    main()