"""Execute the stored SQL again and compare the outcome with the stored EX."""
import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.sql import normalise, run_query  # noqa: E402


def load_gold(dataset, path):
    """bird_dev: dev.json. kaggledbqa: the repository's examples/ directory."""
    if dataset == "bird_dev":
        return {x["question_id"]: x["SQL"] for x in json.loads(Path(path).read_text())}
    gold = {}
    for file in sorted(Path(path).glob("*_test.json"), key=lambda p: p.name.removesuffix("_test.json")):
        for x in json.loads(file.read_text()):
            gold[len(gold)] = x["query"]
    return gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["bird_dev", "kaggledbqa"])
    ap.add_argument("--gold", required=True, help="dev.json, or KaggleDBQA examples/ directory")
    ap.add_argument("--db-dir", required=True, help="contains <db_id>/<db_id>.sqlite")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    gold, total, differ = load_gold(a.dataset, a.gold), 0, 0
    files = sorted((ROOT / "results" / "predictions").glob(f"*__{a.dataset}__*.jsonl"))
    rows_by_file = {p: [json.loads(line) for line in p.read_text().splitlines()] for p in files}
    jobs = {(r["db_id"], sql) for rows in rows_by_file.values() for r in rows if r["sql"]
            for sql in (r["sql"], gold[r["qid"]])}
    print(f"{len(jobs)} distinct queries", flush=True)

    # Execute every distinct query once, keeping only a digest of the normalised rows.
    def execute(job):
        db, sql = job
        status, rows = run_query(Path(a.db_dir) / db / f"{db}.sqlite", sql)
        if status != "ok":
            return job, (status, None, None)
        normalised = normalise(rows)
        return job, (status, hash(tuple(normalised)), hash(frozenset(Counter(normalised).items())))

    with ThreadPoolExecutor(a.workers) as pool:
        cache = dict(pool.map(execute, sorted(jobs)))

    for path in files:
        changed = 0
        for r in rows_by_file[path]:
            ex = 0
            if r["sql"]:
                status, ordered, unordered = cache[(r["db_id"], r["sql"])]
                gold_status, gold_ordered, gold_unordered = cache[(r["db_id"], gold[r["qid"]])]
                if status == gold_status == "ok":
                    ex = int(ordered == gold_ordered if "order by" in gold[r["qid"]].lower()
                             else unordered == gold_unordered)
            total += 1
            changed += ex != r["ex"]
        differ += changed
        print(f"{path.name}: {changed} differ", flush=True)
    print(f"TOTAL {total} rows, {differ} differ")


if __name__ == "__main__":
    main()
