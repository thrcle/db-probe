"""Rebuild hints and compare them with stored reference hints (read-only on all inputs).

The reference file is {"hints": {"<prefix>|<question id>": {"text": ...}}}.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dbprobe import DBProbe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--db-dir", required=True, help="contains <db_id>/<db_id>.sqlite")
    ap.add_argument("--questions", required=True, help='[{"qid" or "question_id", "db_id", "question"}]')
    ap.add_argument("--reference", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--report", default="")
    a = ap.parse_args()

    load = lambda p: json.loads(Path(p).read_text())
    schemas = {t["db_id"]: t for t in load(a.tables)}
    reference = load(a.reference)["hints"]
    by_db = collections.defaultdict(list)
    for q in load(a.questions):
        by_db[q["db_id"]].append(q)

    probe, total = DBProbe(), collections.Counter()
    for db, questions in sorted(by_db.items()):
        index = probe.build_index(Path(a.db_dir) / db / f"{db}.sqlite", schemas[db])
        c = collections.Counter()
        for q in questions:
            new = probe.hint(index, q["question"])
            old = reference[f"{a.prefix}|{q.get('qid', q.get('question_id'))}"]["text"]
            c["questions"] += 1
            c["identical_questions"] += new == old
            new_l = dict(l.split(": ", 1) for l in new.split("\n") if ": " in l)
            old_l = dict(l.split(": ", 1) for l in old.split("\n") if ": " in l)
            for key in old_l.keys() | new_l.keys():
                c["lines"] += 1
                c["identical_lines"] += new_l.get(key) == old_l.get(key)
                c["same_value_set_lines"] += (set(new_l.get(key, "").split(" | "))
                                              == set(old_l.get(key, "").split(" | ")))
        total += c
        print(db, dict(c), flush=True)
        del index
    print("TOTAL", dict(total))
    if a.report:
        Path(a.report).write_text(json.dumps(total))


if __name__ == "__main__":
    main()
