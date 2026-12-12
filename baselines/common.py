"""Shared input/output handling for the baseline builders."""
import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def parser(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--questions", required=True, help='[{"question_id", "db_id", "question"}]')
    ap.add_argument("--tables", required=True, help="tables.json")
    ap.add_argument("--db-dir", required=True, help="contains <db_id>/<db_id>.sqlite")
    ap.add_argument("--out", required=True)
    return ap


def load(args):
    """(questions grouped by database, tables.json entries by database). Gold fields are dropped."""
    by_db = defaultdict(list)
    for q in json.loads(Path(args.questions).read_text()):
        by_db[q["db_id"]].append({"qid": q.get("qid", q.get("question_id")), "question": q["question"]})
    schemas = {t["db_id"]: t for t in json.loads(Path(args.tables).read_text())}
    return by_db, schemas


def db_path(args, db):
    return (Path(args.db_dir) / db / f"{db}.sqlite").resolve()


def write_new(path, data):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:     # never overwrite results
        json.dump(data, f, ensure_ascii=False)


def use_upstream(path, commit):
    """Put a checkout of another project on sys.path; warn if it is not the commit used in the paper."""
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != commit:
        print(f"warning: {path} is at {head or 'an unknown commit'}, the paper used {commit}", file=sys.stderr)
    sys.path.insert(0, str(Path(path).resolve()))
