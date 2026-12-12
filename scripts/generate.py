"""Generate and score SQL.

Conditions: ddl, db-probe, hints (a hint file from a baseline or scripts/build_hints.py),
schema (a schema-text file from baselines.mschema, used instead of the DDL).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dbprobe import DBProbe  # noqa: E402
from evaluation.llm import generate  # noqa: E402
from evaluation.prompt import build_messages  # noqa: E402
from evaluation.sql import extract_sql, run_query, same_result  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen", "luna"])
    ap.add_argument("--condition", required=True, choices=["ddl", "db-probe", "hints", "schema"])
    ap.add_argument("--file", help="{question id: text}, required for hints and schema")
    ap.add_argument("--questions", required=True, help='[{"question_id", "db_id", "question", "SQL"}] (BIRD dev.json)')
    ap.add_argument("--tables", required=True)
    ap.add_argument("--db-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; results are never overwritten")
    if a.condition in ("hints", "schema") and not a.file:
        sys.exit("--file is required for this condition")
    texts = json.loads(Path(a.file).read_text()) if a.file else {}
    questions = json.loads(Path(a.questions).read_text())
    questions = questions[: a.limit] if a.limit else questions
    schemas = {t["db_id"]: t for t in json.loads(Path(a.tables).read_text())}
    probe, indexes = DBProbe(), {}
    with out.open("x") as f:
        for q in questions:
            db, hint = q["db_id"], ""
            path = Path(a.db_dir) / db / f"{db}.sqlite"
            if a.condition == "db-probe":
                if db not in indexes:
                    indexes[db] = probe.build_index(path, schemas[db])
                hint = probe.hint(indexes[db], q["question"])
            elif a.condition == "hints":
                hint = texts[str(q["question_id"])]
            schema = texts[str(q["question_id"])] if a.condition == "schema" else schemas[db]
            sql = extract_sql(generate(build_messages(schema, q["question"], hint), a.model))
            ex = 0
            if sql:
                gold_status, gold_rows = run_query(path, q["SQL"])
                status, rows = run_query(path, sql)
                ex = int(status == gold_status == "ok" and same_result(rows, gold_rows, q["SQL"]))
            f.write(json.dumps({"qid": q["question_id"], "db_id": db, "sql": sql, "ex": ex}, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
