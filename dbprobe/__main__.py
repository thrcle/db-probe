"""python -m dbprobe --db my.sqlite --tables tables.json --db-id my_db --question "..." """
import argparse
import json

from .hint import DBProbe


def main():
    ap = argparse.ArgumentParser(description="Print the DB-Probe hint for one question.")
    ap.add_argument("--db", required=True, help="SQLite file")
    ap.add_argument("--tables", required=True, help="Spider/BIRD style tables.json")
    ap.add_argument("--db-id", required=True)
    ap.add_argument("--question", required=True)
    a = ap.parse_args()
    with open(a.tables) as f:
        schema = next(t for t in json.load(f) if t["db_id"] == a.db_id)
    probe = DBProbe()
    print(probe.hint(probe.build_index(a.db, schema), a.question))


if __name__ == "__main__":
    main()
